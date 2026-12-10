"""Packed n-gram hashes and direct gather from the worker's registered host view."""
import math

import torch
import torch.nn.functional as F

from .engram import EPS


class TokenHistory:
    """Two committed raw predecessor IDs per slot. Restore/reset at admission boundaries."""

    def __init__(self, slots, pad_id, device):
        self.pad_id = pad_id
        self.host = torch.full((slots, 2), pad_id, dtype=torch.long,
                               pin_memory=torch.device(device).type == "cuda")
        self.device = self.host.to(device, copy=True)

    def restore(self, slot, accepted):
        if torch.is_tensor(accepted) and accepted.device.type != "cpu":
            raise ValueError("restore requires committed host token IDs")
        ids = torch.as_tensor(accepted, dtype=torch.long).reshape(-1)[-2:]
        if not 0 <= slot < len(self.host):
            raise IndexError(f"Invalid token history slot {slot}")
        row = self.host[slot]
        row.fill_(self.pad_id)
        if len(ids):
            row[2-len(ids):].copy_(ids)
        # DMA owns a separate pinned snapshot until the copy event retires.
        # The next accepted token can update the authoritative row immediately.
        if self.device.is_cuda:
            snapshot = torch.empty_like(row, pin_memory=True)
            snapshot.copy_(row)
            self.device[slot].copy_(snapshot, non_blocking=True)
        else:
            self.device[slot].copy_(row)

    def commit(self, slot, accepted):
        ids = torch.as_tensor(accepted, dtype=torch.long)
        if ids.device.type != "cpu" or ids.ndim != 1:
            raise ValueError("commit requires a vector of accepted host token IDs")
        self.restore(slot, torch.cat((self.host[slot], ids[-2:])))


def packed_hash(ids, predecessors, external, table, odd, primes, pad_id, skip_ids=()):
    """Predecessors [T,2] newest first. External marks lookbacks across the chunk boundary."""
    source = torch.cat((ids[:, None], predecessors), 1)
    known = (source >= 0) & (source < len(table))
    mapped = torch.where(known, table[source.clamp(0, len(table)-1).long()], table[pad_id]).long()
    dead = ~known[:, 1:] & ((predecessors >= 0) | ~external)
    mapped_old = torch.where(dead.int().cumsum(1) > 0, table[pad_id], mapped[:, 1:])
    bigram = mapped[:, 0] * odd[0] ^ mapped_old[:, 0] * odd[1]
    mixes = torch.stack((bigram, bigram ^ mapped_old[:, 1] * odd[2]), 1)
    offsets = (primes.flatten().cumsum(0) - primes.flatten()).view_as(primes)
    buckets = (mixes[:, :, None].remainder(primes) + offsets).flatten(1)
    live = known[:, 0] & (ids != pad_id)
    for token in skip_ids:
        live &= ids != token
    return buckets.masked_fill(~live[:, None], -1).int()


class MappedEmbedding:
    """Retain the shared CPU tensor for the entire lifetime of its CUDA array view."""

    def __init__(self, host_table, device):
        if (host_table.device.type != "cpu" or not host_table.is_pinned()
                or host_table.dtype != torch.bfloat16 or host_table.ndim != 2
                or host_table.size(1) != 96 or not host_table.is_contiguous()):
            raise ValueError("Engram requires a contiguous, registered BF16 host table [rows,96]")
        from cuda.bindings import runtime
        with torch.cuda.device(device):
            status, address = runtime.cudaHostGetDevicePointer(host_table.data_ptr(), 0)
            if int(status) != 0:
                raise RuntimeError(f"cudaHostGetDevicePointer failed with {status}")
            self.host = host_table
            self.address = int(address)
            self.device = torch.device("cuda", torch.cuda.current_device())

    def gather_norm(self, buckets, gamma):
        from batchgen_kernels.triton.hy4_flash import engram_lookup_kernel
        if (buckets.device != self.device or gamma.device != self.device or
                gamma.shape != (buckets.size(1), 96) or gamma.dtype != torch.bfloat16):
            raise ValueError("Engram gather requires colocated 16-head hashes and norm weights")
        heads = buckets.size(1)
        out = gamma.new_empty((len(buckets), heads * 96))
        engram_lookup_kernel[(buckets.numel(),)](self.address, buckets.contiguous(), gamma.contiguous(),
                                                out, heads, 96, 128)
        return out

def update_carrier(module, carrier, buckets, embedding, norm_weights, projection, bias, first_head=0, tp_group=None):
    """projection and bias stack the four key projections, then the value projection."""
    buckets = buckets[:, first_head:first_head + len(norm_weights)]
    looked_up = embedding.gather_norm(buckets, norm_weights)
    projected = F.linear(looked_up, projection, bias).unflatten(-1, (5, -1))
    if tp_group is not None:
        torch.distributed.all_reduce(projected, group=tp_group)
    value = projected[:, 4].float()
    signal = module.unified_pre_gamma * value * torch.rsqrt(value.square().mean(-1, keepdim=True) + EPS)
    deltas = []
    for c in range(4):
        key = module.norm_key[c](projected[:, c]).bfloat16()
        query = module.norm_query[c](carrier[:, c]).bfloat16()
        dot = ((key * query).sum(-1).float() / math.sqrt(key.size(-1))).bfloat16()
        root = (dot.sign() * dot.float().abs().clamp_min(1e-6).sqrt()).bfloat16()
        gate = root.sigmoid().float().unsqueeze(-1)
        deltas.append(((gate + module.unified_per_hc_scales[c]) * signal).bfloat16())
    return torch.where((buckets >= 0).any(1)[:, None, None], carrier + torch.stack(deltas, 1), carrier)
