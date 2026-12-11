"""Translate each packed query's 512-token causal window to physical MLA rows."""
import torch


def swa_rows(positions, slots, block_table, page_size):
    if (positions.ndim != 1 or slots.shape != positions.shape or block_table.ndim != 2
            or page_size <= 0 or not block_table.size(1)):
        raise ValueError("Invalid SWA positions, sequence slots or page table")
    if any(t.dtype != torch.int32 or t.device != positions.device or not t.is_contiguous()
           for t in (positions, slots, block_table)):
        raise ValueError("SWA metadata must be contiguous int32 on the same device")
    if positions.is_cuda:
        from batchgen_kernels.triton.hy4_flash import swa_rows_kernel
        rows = positions.new_empty((len(positions), 512))
        lengths = torch.empty_like(positions)
        if len(positions):
            swa_rows_kernel[(len(positions),)](positions, slots, block_table, rows, lengths,
                                              page_size, block_table.stride(0), block_table.size(1))
        return rows, lengths
    logical = (positions - 511).clamp_min(0)[:, None] + torch.arange(512)
    page_index = logical // page_size
    pages = block_table[slots.clamp_min(0).long()[:, None], page_index.clamp_max(block_table.size(1)-1)]
    valid = ((logical <= positions[:, None]) & (slots[:, None] >= 0)
             & (page_index < block_table.size(1)) & (pages >= 0))
    rows = torch.where(valid, pages * page_size + logical % page_size, -1).int()
    return rows, torch.where(slots >= 0, (positions + 1).clamp(0, 512), 0)
