"""Single-node Flash side state indexed by the primary host KV allocator's page IDs."""
import os
from pathlib import Path
import tempfile

import torch

from .wrappers import FlashPrefixState


class FlashHostPages:
    """All ranks map one RAM-backed arena. Primary host page leases govern reuse."""

    def __init__(self, data, page_tokens, layers):
        if page_tokens < 4 or page_tokens % 4:
            raise ValueError(f"Flash host page size {page_tokens} must contain whole index groups")
        self.page_tokens, self.layers = page_tokens, tuple(layers)
        # A full page is a possible prefix endpoint. Keep its last two raw IDs.
        # A partial endpoint additionally owns its ring. Full-page restores
        # start a new group and never read the preceding group's raw members.
        n = len(self.layers)
        self.record_bytes = 24 + n * ((page_tokens // 4) * 132 + 4 * 131 * 4)
        if self.record_bytes % 8 != 0:
            raise ValueError(f"Flash host arena record_bytes={self.record_bytes} must be 8-byte aligned")
        # The first retained KV page identifies the sequence across rank changes.
        # Wave 4A namespaces shared prefixes by image identity including delta.
        # Keep this host-only column outside the kernel-visible record stride.
        pages = data.numel() // (self.record_bytes + 4)
        split = pages * self.record_bytes
        self.mrope_position_delta = data[split:].view(torch.int32)
        self.data = data[:split].view(pages, self.record_bytes)
        self.lengths = self.data[:, :8].view(torch.int64).reshape(-1)
        self.raw_ids = self.data[:, 8:24].view(torch.int64)
        cut = 24 + n * page_tokens // 4 * 132
        self.groups = self.data[:, 24:cut].reshape(-1, n, page_tokens // 4, 132)
        self.tails = self.data[:, cut:].view(torch.float32).reshape(-1, n, 1, 4, 131)

    @classmethod
    def create(cls, pages, page_tokens, layers, world, rank):
        stride = 28 + len(layers) * (page_tokens // 4 * 132 + 4 * 131 * 4)
        if pages <= 0:
            raise ValueError("Flash requires positive host KV capacity")
        if world == 1:
            return cls(torch.zeros(pages * stride, dtype=torch.uint8), page_tokens, layers)
        dist = torch.distributed
        # One pathname is exchanged during startup. Remove it once every
        # process holds its mapping. The kernel releases RAM on last unmap.
        file = tempfile.NamedTemporaryFile(dir="/dev/shm", prefix="batchgen-hy4-") if rank == 0 else None
        try:
            path = [file.name if file else None]
            if file:
                os.ftruncate(file.fileno(), pages * stride)
            dist.broadcast_object_list(path, src=0)
            if Path(path[0]).stat().st_size != pages * stride:
                raise ValueError("Flash ranks disagree on the host page arena geometry")
            data = torch.from_file(path[0], shared=True, size=pages * stride, dtype=torch.uint8)
            dist.barrier()
        finally:
            if file:
                file.close()
        return cls(data, page_tokens, layers)

    def map_device(self, device):
        from cuda.bindings import runtime
        with torch.cuda.device(device):
            status, = runtime.cudaHostRegister(self.data.data_ptr(), self.data.numel(), 2)
            if int(status):
                raise RuntimeError(f"cudaHostRegister(Flash host prefix arena) returned {status}")
            status, address = runtime.cudaHostGetDevicePointer(self.data.data_ptr(), 0)
            if int(status):
                runtime.cudaHostUnregister(self.data.data_ptr())
                raise RuntimeError(f"cudaHostGetDevicePointer(Flash host prefix arena) returned {status}")
            self.address = int(address)

    def close(self):
        if hasattr(self, "address"):
            from cuda.bindings import runtime
            status, = runtime.cudaHostUnregister(self.data.data_ptr())
            if int(status):
                raise RuntimeError(f"Flash prefix arena unregister returned {status}")
            del self.address

    def commit_decode(self, state, ids, positions, slots, host_pages, table, publish):
        from batchgen_kernels.triton.hy4_flash import commit_index_state_kernel, commit_raw_history_kernel
        if publish:
            for i, layer in enumerate(self.layers):
                pool = state.pools[layer]
                commit_index_state_kernel[(len(ids),)](
                    self.address, pool.data, pool.tail.device, table, host_pages, positions, slots,
                    self.page_tokens, self.record_bytes, len(self.layers), i, table.size(1))
        commit_raw_history_kernel[(len(ids),)](
            self.address, state.history.device, ids, positions, slots, host_pages, self.record_bytes, publish)

    def _pages(self, pages, length):
        count = (length + self.page_tokens - 1) // self.page_tokens
        used = list(pages[:count])
        if (length < 0 or len(used) != count or len(set(used)) != count
                or any(not 0 <= p < len(self.data) for p in used)):
            raise ValueError("Flash host state disagrees with the primary KV page table")
        return used

    def store(self, pages, start, ids, saved, *, destination_start=None):
        """Publish just the new suffix. Segment pseudo-sequences start locally at zero."""
        end = saved.length
        dest = start if destination_start is None else destination_start
        if ids.device.type != "cpu" or ids.numel() != end - start or not ids.numel():
            raise ValueError("Flash prefix publication requires the committed raw token IDs")
        shift = start - dest
        used = self._pages(pages, end - shift)
        if shift % self.page_tokens:
            raise ValueError("A Flash segment must begin on a host KV page boundary")
        for j in range(dest // self.page_tokens, len(used)):
            p = used[j]
            base = shift + j * self.page_tokens
            stop = min(base + self.page_tokens, end)
            a, b = max(start, base) // 4, stop // 4
            for i, layer in enumerate(self.layers):
                self.groups[p, i, a-base//4:b-base//4].copy_(saved.groups[layer][a:b])
                if stop == end and end % 4:
                    self.tails[p, i].copy_(saved.tails[layer])
            if stop == end:
                history = saved.raw_ids
            elif stop - start == 1:
                history = torch.stack((self.raw_ids[p, 1], ids[0]))
            else:
                history = ids[stop-start-2:stop-start]
            if history.numel() != 2:
                raise ValueError("Missing raw IDs at a Flash host page boundary")
            self.raw_ids[p].copy_(history)
            self.lengths[p] = stop

    def load(self, pages, length):
        if length <= 0:
            raise ValueError("Flash restore requires a nonempty accepted prefix")
        used = self._pages(pages, length)
        for j, p in enumerate(used):
            if self.lengths[p].item() != min(length, (j+1)*self.page_tokens):
                raise ValueError(f"Missing Flash side state at host page {p}, prefix length {length}")
        groups = {layer: self.groups[used, i].reshape(-1, 132)[:length//4].clone()
                  for i, layer in enumerate(self.layers)}
        tails = {layer: (self.tails[used[-1], i].clone() if length % 4
                         else torch.zeros_like(self.tails[used[-1], i]))
                 for i, layer in enumerate(self.layers)}
        return FlashPrefixState(length, self.raw_ids[used[-1]].clone(), groups, tails)

    def restore_batch_cuda(self, state, host_tables, group_tables, lengths, state_slots, device):
        """Restore compressed groups, partial tails, and raw history on GPU from zero-copy arena."""
        from batchgen_kernels.triton.hy4_flash import (
            restore_index_groups_kernel,
            restore_index_tail_kernel,
            restore_raw_history_kernel,
        )

        n = len(lengths)
        if not n:
            return
        if not hasattr(self, "address"):
            raise RuntimeError("Flash host arena must be device-mapped before CUDA restore")
        page_tokens = self.page_tokens
        page_groups = page_tokens // 4
        # Vectorized host-side length verification (no per-page .item() loop or tensor clones).
        flat_pages = []
        flat_expected = []
        used_host_rows = []
        max_hcols = 1
        max_gcols = 1
        max_groups = 0
        for pages, gpages, length in zip(host_tables, group_tables, lengths, strict=True):
            used = self._pages(pages, length) if length > 0 else []
            used_host_rows.append(used)
            if used:
                max_hcols = max(max_hcols, len(used))
                for j, p in enumerate(used):
                    flat_pages.append(p)
                    flat_expected.append(min(length, (j + 1) * page_tokens))
            if gpages:
                max_gcols = max(max_gcols, len(gpages))
            max_groups = max(max_groups, length // 4)
        if flat_pages:
            idx_t = torch.tensor(flat_pages, dtype=torch.long)
            exp_t = torch.tensor(flat_expected, dtype=torch.int64)
            if not torch.equal(self.lengths[idx_t], exp_t):
                raise ValueError("Missing Flash side state at a host page during batch restore")
        host_mat = torch.full((n, max_hcols), -1, dtype=torch.int32)
        group_mat = torch.full((n, max_gcols), -1, dtype=torch.int32)
        for row, (used, gpages) in enumerate(zip(used_host_rows, group_tables, strict=True)):
            if used:
                host_mat[row, :len(used)] = torch.tensor(used, dtype=torch.int32)
                state.history.host[state_slots[row]].copy_(self.raw_ids[used[-1]])
            else:
                state.history.host[state_slots[row]].fill_(state.history.pad_id)
            if gpages:
                group_mat[row, :len(gpages)] = torch.tensor(gpages, dtype=torch.int32)
        host_dev = host_mat.pin_memory().to(device, non_blocking=True)
        group_dev = group_mat.pin_memory().to(device, non_blocking=True)
        len_dev = torch.tensor(lengths, dtype=torch.int32).pin_memory().to(device, non_blocking=True)
        slot_dev = torch.tensor(state_slots, dtype=torch.int32).pin_memory().to(device, non_blocking=True)
        num_layers = len(self.layers)
        for i, layer in enumerate(self.layers):
            pool = state.pools[layer]
            if max_groups > 0:
                restore_index_groups_kernel[(n, max_groups)](
                    self.address, pool.data, host_dev, group_dev, len_dev,
                    max_hcols, max_gcols, i,
                    PAGE_GROUPS=page_groups, RECORD=self.record_bytes,
                )
            restore_index_tail_kernel[(n,)](
                self.address, pool.tail.device, host_dev, len_dev, slot_dev,
                max_hcols, i,
                PAGE_TOKENS=page_tokens, PAGE_GROUPS=page_groups,
                RECORD=self.record_bytes, LAYERS=num_layers,
            )
        restore_raw_history_kernel[(n,)](
            self.address, state.history.device, host_dev, len_dev, slot_dev,
            max_hcols,
            PAGE_TOKENS=page_tokens, RECORD=self.record_bytes,
            PAD_ID=int(state.history.pad_id),
        )

    def store_prefill_batch_cuda(self, state, host_tables, group_tables, starts, ends,
                                 dest_starts, cpu_ids_list, device):
        """Publish prefill compressed groups and tails to zero-copy host arena in one GPU pass."""
        from batchgen_kernels.triton.hy4_flash import (
            store_prefill_index_groups_kernel,
            store_prefill_index_tail_kernel,
        )

        n = len(starts)
        if not n:
            return
        if not hasattr(self, "address"):
            raise RuntimeError("Flash host arena must be device-mapped before CUDA store")
        page_tokens = self.page_tokens
        page_groups = page_tokens // 4
        shifts = []
        used_host_rows = []
        max_hcols = 1
        max_gcols = 1
        max_new_groups = 0
        for pages, gpages, start, end, dest, ids in zip(
            host_tables, group_tables, starts, ends, dest_starts, cpu_ids_list, strict=True
        ):
            if ids.device.type != "cpu" or ids.numel() != end - start or not ids.numel():
                raise ValueError("Flash prefix publication requires the committed raw token IDs")
            shift = start - dest
            if shift % page_tokens:
                raise ValueError("A Flash segment must begin on a host KV page boundary")
            used = self._pages(pages, end - shift)
            shifts.append(shift)
            used_host_rows.append(used)
            max_hcols = max(max_hcols, len(used))
            if gpages:
                max_gcols = max(max_gcols, len(gpages))
            max_new_groups = max(max_new_groups, (end // 4) - (start // 4))
        host_mat = torch.full((n, max_hcols), -1, dtype=torch.int32)
        group_mat = torch.full((n, max_gcols), -1, dtype=torch.int32)
        for row, (used, gpages) in enumerate(zip(used_host_rows, group_tables, strict=True)):
            host_mat[row, :len(used)] = torch.tensor(used, dtype=torch.int32)
            if gpages:
                group_mat[row, :len(gpages)] = torch.tensor(gpages, dtype=torch.int32)
        host_dev = host_mat.pin_memory().to(device, non_blocking=True)
        group_dev = group_mat.pin_memory().to(device, non_blocking=True)
        starts_dev = torch.tensor(starts, dtype=torch.int32).pin_memory().to(device, non_blocking=True)
        ends_dev = torch.tensor(ends, dtype=torch.int32).pin_memory().to(device, non_blocking=True)
        shifts_dev = torch.tensor(shifts, dtype=torch.int32).pin_memory().to(device, non_blocking=True)
        num_layers = len(self.layers)
        for i, layer in enumerate(self.layers):
            pool = state.pools[layer]
            if max_new_groups > 0:
                store_prefill_index_groups_kernel[(n, max_new_groups)](
                    self.address, pool.data, host_dev, group_dev,
                    starts_dev, ends_dev, shifts_dev,
                    max_hcols, max_gcols, i,
                    PAGE_GROUPS=page_groups, RECORD=self.record_bytes,
                )
            store_prefill_index_tail_kernel[(n,)](
                self.address, pool.tail.device, host_dev, ends_dev, shifts_dev,
                max_hcols, i,
                PAGE_TOKENS=page_tokens, PAGE_GROUPS=page_groups,
                RECORD=self.record_bytes, LAYERS=num_layers,
            )
        # Single stream sync makes all zero-copy GPU->host writes visible before
        # updating host page raw_ids and lengths.
        torch.cuda.current_stream(device).synchronize()
        for row, (used, start, end, dest, shift, ids) in enumerate(
            zip(used_host_rows, starts, ends, dest_starts, shifts, cpu_ids_list, strict=True)
        ):
            state.history.commit(row, ids)
            end_history = state.history.host[row]
            for j in range(dest // page_tokens, len(used)):
                p = used[j]
                base = shift + j * page_tokens
                stop = min(base + page_tokens, end)
                if stop == end:
                    history = end_history
                elif stop - start == 1:
                    history = torch.stack((self.raw_ids[p, 1], ids[0]))
                else:
                    history = ids[stop - start - 2:stop - start]
                if history.numel() != 2:
                    raise ValueError("Missing raw IDs at a Flash host page boundary")
                self.raw_ids[p].copy_(history)
                self.lengths[p] = stop
