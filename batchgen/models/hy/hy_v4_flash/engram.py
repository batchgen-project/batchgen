"""Checkpoint token mapping, prime-vocabulary hashing and eager Engram residual update."""

import math
import numpy as np
import torch
from torch import nn

from .layers import HyV4RMSNorm

EPS = 2.0 ** -23
SKIP_IDS = (120002, 120120, 120124)


def hash_parameters(lookup_table, pad_id, vocab_size, seed, layer_number):
    if lookup_table.dtype != torch.int32 or lookup_table.ndim != 1:
        raise ValueError("Engram lookup_table must be an int32 vector")
    if not 0 <= pad_id < len(lookup_table) <= vocab_size:
        raise ValueError("Engram pad ID or lookup_table length outside vocabulary")
    high = int(lookup_table.max())
    if int(lookup_table.min()) < 0 or high >= vocab_size:
        raise ValueError("Engram lookup_table contains invalid mapped IDs")
    rng = np.random.default_rng(seed + 10007 * layer_number)
    limit = max(1, (np.iinfo(np.int64).max // (high + 1)) // 2)
    odd = rng.integers(0, limit, size=3, dtype=np.int64) * 2 + 1
    extended = torch.cat((lookup_table, lookup_table[pad_id].expand(vocab_size - len(lookup_table))))
    return extended, torch.as_tensor(odd, device=extended.device)


def hash_tokens(ids, history, table, multipliers, primes, pad_id, skip_ids=()):
    """Hash one chunk. History contains up to two committed raw IDs in chronological order."""
    if ids.ndim != 1 or history.ndim != 1 or len(history) > 2:
        raise ValueError("Expected one sequence and at most two raw predecessor IDs")
    source = torch.cat((ids.new_full((2 - len(history),), pad_id), history, ids))
    in_vocab = (source >= 0) & (source < len(table))
    live = in_vocab[2:] & (ids != pad_id)
    for skip in skip_ids:
        live &= ids != skip
    mapped = table[source.clamp(0, len(table) - 1).long()].long()
    mapped = torch.where(in_vocab, mapped, table[pad_id])
    # A negative external lookback is unknown. It contributes mapped pad,
    # but an older known predecessor can still contribute to the trigram.
    # A known invalid in-chunk ID blocks all older shifts. Skip IDs affect
    # only their own output row and remain ordinary mapped predecessors.
    dead = ~in_vocab
    dead[:2] &= source[:2] >= 0
    mix = mapped[2:] * multipliers[0]
    blocked = dead[2:]
    buckets = []
    offsets = primes.flatten().cumsum(0).reshape_as(primes) - primes
    for shift in (1, 2):
        sl = slice(2 - shift, len(source) - shift)
        blocked = blocked | dead[sl]
        predecessor = torch.where(blocked, table[pad_id], mapped[sl])
        mix = mix ^ (predecessor * multipliers[shift])
        buckets.append(mix[:, None].remainder(primes[shift - 1]) + offsets[shift - 1])
    return torch.cat(buckets, dim=-1).masked_fill(~live[:, None], -1).int()


class Engram(nn.Module):
    def __init__(self, config, layer_number):
        super().__init__()
        spec = config.engram
        self.layer_number = layer_number
        self.vocab_size = config.vocab_size
        self.seed = spec["seed"]
        self.pad_id = spec["pad_id"]
        self.skip_ids = tuple(spec.get("skip_ids", SKIP_IDS))
        primes = spec["layer_head_vocab_sizes"][str(layer_number)]
        heads = spec["n_head_per_ngram"]
        if len(primes) != 2 or any(len(row) != heads for row in primes):
            raise ValueError("Engram needs one prime per head for each of orders 2 and 3")
        if spec["max_ngram_size"] != 3 or spec["n_embed_per_ngram"] % heads:
            raise ValueError("Unsupported Engram embedding layout")
        dim = spec["n_embed_per_ngram"] // heads
        width, d, streams = 2 * heads * dim, config.hidden_size, config.hc_mult
        self.register_buffer("primes", torch.tensor(primes, dtype=torch.long), persistent=False)
        size = spec.get("lookup_table_size", min(config.vocab_size, 120818))
        self.register_buffer("lookup_table", torch.full((size,), -1, dtype=torch.int32))
        self.register_buffer("mapped_vocab", None, persistent=False)
        self.register_buffer("multipliers", None, persistent=False)
        self.multi_head_embedding = nn.Module()
        self.multi_head_embedding.embedding = nn.Embedding(sum(map(sum, primes)), dim, dtype=torch.bfloat16)
        self.lookup_per_head_norms = nn.ModuleList(HyV4RMSNorm(dim, EPS) for _ in range(2 * heads))
        self.key_projs = nn.ModuleList(nn.Linear(width, d) for _ in range(streams))
        self.value_proj = nn.Linear(width, d)
        self.norm_key = nn.ModuleList(HyV4RMSNorm(d, EPS) for _ in range(streams))
        self.norm_query = nn.ModuleList(HyV4RMSNorm(d, EPS) for _ in range(streams))
        self.unified_pre_gamma = nn.Parameter(torch.ones(d))
        self.unified_per_hc_scales = nn.ParameterList(nn.Parameter(torch.zeros(d)) for _ in range(streams))

    def prepare_hash(self):
        self.mapped_vocab, self.multipliers = hash_parameters(
            self.lookup_table, self.pad_id, self.vocab_size, self.seed, self.layer_number)

    def forward(self, carrier, ids, history):
        if self.mapped_vocab is None:
            raise RuntimeError("Engram lookup_table must be loaded before forward")
        buckets = hash_tokens(ids, history, self.mapped_vocab, self.multipliers,
                              self.primes, self.pad_id, self.skip_ids)
        rows = self.multi_head_embedding.embedding(buckets.clamp_min(0).long())
        rows = rows.masked_fill((buckets < 0).unsqueeze(-1), 0)
        x = torch.cat([norm(rows[:, h]) for h, norm in enumerate(self.lookup_per_head_norms)], dim=-1)
        value = self.value_proj(x).float()
        signal = self.unified_pre_gamma * value * torch.rsqrt(value.square().mean(-1, keepdim=True) + EPS)
        updates = []
        for c, projection in enumerate(self.key_projs):
            key = self.norm_key[c](projection(x)).bfloat16()
            query = self.norm_query[c](carrier[:, c]).bfloat16()
            dot = (key * query).sum(-1)
            scaled = (dot.float() / math.sqrt(key.size(-1))).bfloat16()
            root = (scaled.sign() * scaled.float().abs().clamp_min(1e-6).sqrt()).bfloat16()
            gate = root.sigmoid().float().unsqueeze(-1)
            updates.append(((gate + self.unified_per_hc_scales[c]) * signal).bfloat16())
        delta = torch.stack(updates, dim=1)
        return torch.where((buckets >= 0).any(-1)[:, None, None], carrier + delta, carrier)
