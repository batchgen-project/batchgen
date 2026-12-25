from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sympy import nextprime
from torch import nn

from batchgen_kernels.ue8m0 import BlockLinear, decode_ue8m0

MODULE_CONTRACT = {
    "purpose": "Hash text history and gate host Engram lookups into HC streams.",
    "state_lifetime": "phase",
    "owned_mutable_state": (
        "NgramHashState.cache",
        "NgramHashState.position",
        "DeepSeekV41EngramModule.embed",
    ),
    "allowed_collaborators": ("batchgen_kernels.ue8m0",),
}


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Map every token id onto a smaller id space where tokens that normalize alike collapse together.

    N-grams are hashed over these compressed ids, so " The", "the" and "THE" all hash the same way.
    Returns the lookup plus the size of the compressed vocab -- and that size matters beyond bounds
    checking, because every hash multiplier is derived from it.
    """
    from tokenizers import Regex, normalizers

    # a private-use char, so a token that is exactly one space survives Strip() instead of
    # collapsing to the empty string and merging with unrelated tokens
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    # the raw Rust tokenizer, matching what training decodes with (no clean_up_tokenization_spaces)
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            # a partial UTF-8 byte token: nothing to normalize, so key it by its raw form
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text

        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id

    return lookup, len(key_to_new)


def compute_hash_multipliers(
    layer_ids: tuple[int, ...], max_ngram_size: int, tokenizer_vocab_size: int
) -> torch.Tensor:
    """One multiplier per (layer, lookback), from a per-layer RNG so layers hash differently.

    Kept odd, and bounded so that `token_id * multiplier` cannot overflow int64.
    """
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // tokenizer_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(
            low=0,
            high=multiplier_bound,
            size=(max_ngram_size,),
            dtype=np.int64,
        )
        rows.append(torch.tensor(values * 2 + 1))
    return torch.stack(rows)


@dataclass(frozen=True)
class EngramLayout:
    """Bucket layout of the n-gram hash tables.

    A position is hashed as `max_ngram_size - 1` n-grams (2-gram .. max_ngram_size-gram), each split
    over `n_heads` heads. Every (n-gram size, head) pair owns its own prime-sized bucket range in the
    layer's table; the primes are drawn in order and never reused, which keeps the ranges disjoint.
    """

    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]  # table rows, per engram layer
    primes: tuple[
        tuple[tuple[int, ...], ...], ...
    ]  # [layer][n-gram size][head] bucket modulus
    n_heads: int
    head_dim: int

    @classmethod
    def build(
        cls,
        layer_ids=(1, 14),
        max_ngram_size=4,
        n_heads=8,
        head_dim=256,
        vocab_size=16000000,
    ):
        current = vocab_size - 1
        primes = []
        for _ in layer_ids:
            groups = []
            for _ in range(max_ngram_size - 1):
                heads = []
                for _ in range(n_heads):
                    current = int(nextprime(current))
                    heads.append(current)
                groups.append(tuple(heads))
            primes.append(tuple(groups))
        totals = tuple(sum(map(sum, layer)) for layer in primes)
        return cls(
            max_ngram_size,
            tuple(layer_ids),
            totals,
            tuple(primes),
            n_heads,
            head_dim,
        )


@dataclass(frozen=True)
class DeepSeekV41EngramTokenizerMap:
    token_map: torch.Tensor
    vocab_size: int
    pad_id: int

    @classmethod
    def from_tokenizer(
        cls, tokenizer, compressed_vocab_size=99092, engram_pad_token_id=2
    ):
        ids, size = build_compressed_token_map(tokenizer)
        if size != compressed_vocab_size:
            raise ValueError(
                f"compressed vocabulary {size} differs from {compressed_vocab_size}"
            )
        return cls(torch.tensor(ids), size, ids[engram_pad_token_id])


class NgramHashState(nn.Module):
    """Maps each position to the hash ids of the n-grams ending there.

    Ids go through the compressed table, then each position is hashed with the `max_ngram_size - 1`
    tokens before it. Look-back stops at the start of the sequence and at any dead token (an image
    span, cached as DEAD), so an n-gram never spans one. The cache carries all of this across the
    prefill/decode split.
    """

    DEAD = -1

    def __init__(
        self,
        mapping: DeepSeekV41EngramTokenizerMap,
        layout: EngramLayout,
        max_batch_size,
        max_seq_len,
    ):
        super().__init__()
        self.layout = layout
        self.position = 0
        self.batch = None
        self.pad_id = mapping.pad_id
        token_map, vocab_size = mapping.token_map, mapping.vocab_size
        flat = [
            [p for per_ngram in layer for p in per_ngram]
            for layer in layout.primes
        ]
        offsets = [np.cumsum([0, *sizes[:-1]]) for sizes in flat]
        multipliers = compute_hash_multipliers(
            layout.layer_ids, layout.max_ngram_size, vocab_size
        )
        self.register_buffer(
            "primes", torch.tensor(layout.primes), persistent=False
        )
        self.register_buffer(
            "offsets", torch.tensor(np.array(offsets)), persistent=False
        )
        self.register_buffer("multipliers", multipliers, persistent=False)
        self.register_buffer("token_map", token_map, persistent=False)
        self.cache = nn.Buffer(
            torch.empty(max_batch_size, max_seq_len, dtype=torch.int64),
            persistent=False,
        )

    def rollback(self, pos):
        if not 0 <= pos <= self.position:
            raise ValueError("cannot roll forward into uncommitted history")
        self.position = pos

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        start_pos: int,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """token_mask: [B, L], False for tokens that take no part in an n-gram (image spans).
        Returns the hash ids, shaped [B, L, n_engram_layers, n_hash_cols]."""
        batch, seqlen = input_ids.shape
        if (
            not 0 <= start_pos <= self.position
            or start_pos + seqlen > self.cache.size(1)
        ):
            raise ValueError("invalid history interval")
        if batch > self.cache.size(0) or (start_pos and batch != self.batch):
            raise ValueError("history batch mismatch")
        if token_mask is not None and token_mask.shape != input_ids.shape:
            raise ValueError("expected one mask per token")
        compressed = self.token_map.index_select(
            0, input_ids.flatten()
        ).view_as(input_ids)
        if token_mask is not None:
            compressed = torch.where(token_mask, compressed, self.DEAD)
        self.cache[:batch, start_pos : start_pos + seqlen] = compressed

        self.position, self.batch = start_pos + seqlen, batch
        positions = torch.arange(
            start_pos, start_pos + seqlen, device=input_ids.device
        ).expand(batch, seqlen)
        tokens, blocked = [], torch.zeros_like(positions, dtype=torch.bool)
        for shift in range(self.layout.max_ngram_size):
            source = self.cache[:batch].gather(
                1, (positions - shift).clamp_min(0)
            )
            blocked = blocked | (positions < shift) | (source == self.DEAD)
            tokens.append(torch.where(blocked, self.pad_id, source))
        tokens = torch.stack(tokens, dim=-1)  # [B, L, max_ngram_size]

        # XOR the multiplied ids together one lookback at a time, so the running value after step i
        # is the hash of the (i+1)-gram; each lands in its own prime-sized bucket range
        products = (
            tokens.unsqueeze(2) * self.multipliers
        )  # [B, L, n_engram_layers, max_ngram_size]
        rolling, hashes = products[..., 0], []
        for i in range(1, self.layout.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets


class HostEmbedding:
    """Keep mmap-backed weight and scale outside Module.to(). Gather only requested rows."""

    def __init__(self, weight, scale):
        if weight.device.type != "cpu" or scale.device.type != "cpu":
            raise ValueError("Engram tables must reside on host")
        if (
            weight.ndim != 2
            or weight.dtype != torch.float8_e4m3fn
            or weight.size(1) % 32
            or scale.shape != (weight.size(0), weight.size(1) // 32)
        ):
            raise ValueError("expected E4M3FN rows and one UE8M0 per 32 values")
        self.weight, self.scale = weight, scale

    def __call__(self, ids):
        if ids.device.type != "cpu":
            raise ValueError("host lookup requires CPU hash indices")
        rows = ids.flatten()
        values = (
            self.weight.index_select(0, rows).float().view(len(rows), -1, 32)
        )
        scales = decode_ue8m0(self.scale.index_select(0, rows))
        return (
            (values * scales.unsqueeze(-1))
            .to(torch.bfloat16)
            .reshape(*ids.shape, self.weight.size(1))
        )


class DeepSeekV41EngramModule(nn.Module):
    def __init__(
        self,
        embed: HostEmbedding,
        wkv: BlockLinear,
        dim=5120,
        hc_mult=4,
        eps=1e-20,
    ):
        super().__init__()
        self.embed, self.wkv = embed, wkv
        self.hc_mult, self.dim, self.eps = hc_mult, dim, eps
        self.clamp_value = 1e-6
        self.q_weight = nn.Parameter(torch.ones(hc_mult, dim))
        self.k_weight = nn.Parameter(torch.ones(hc_mult, dim))

    def forward(
        self,
        x: torch.Tensor,
        hash_ids: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: [B, L, hc_mult, dim]; hash_ids: [B, L, n_hash_cols]; token_mask: [B, L], False shuts
        the gate so those positions pass through untouched."""
        kv = self.wkv(self.embed(hash_ids).flatten(-2).to(x))
        key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
        key = key.float().unflatten(-1, (self.hc_mult, self.dim))
        weight = (
            self.q_weight.float() * self.k_weight.float()
        )  # only ever used as a product
        h, eps = x.float(), self.eps
        # normalized per (token, hc copy) over `dim`, NOT jointly over the copies
        rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(
            key.square().mean(-1) + eps
        )
        dot = (h * weight * key).sum(-1) * rstd * self.dim**-0.5
        # signed sqrt before the sigmoid, matching the training kernel
        gate = torch.sigmoid(
            torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot)
        )
        if token_mask is not None:
            gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
        return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(
            x.dtype
        )
