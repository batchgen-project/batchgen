"""Eager CPU CSA2. A chunk reads committed history and publishes only deltas."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

from batchgen_kernels.ue8m0 import ceil_to_ue8m0, decode_ue8m0, round_fp8_groups

from .tensor_contract import BackboneConfig
from .vision import RMSNorm

MODULE_CONTRACT = {
    "purpose": "Evaluate causal V4.1 sparse attention and stage prefix-committable KV.",
    "state_lifetime": ("phase", "round"),
    "owned_mutable_state": (
        "DeepSeekV41MultiPoolKVState.window_kv",
        "DeepSeekV41MultiPoolKVState.compressed_kv",
        "DeepSeekV41MultiPoolKVState.indexer_k",
        "DeepSeekV41MultiPoolKVState.tails",
        "DeepSeekV41MultiPoolKVState.engram_history",
        "DeepSeekV41MultiPoolKVState.positions",
        "DeepSeekV41MultiPoolKVState._pending",
        "DeepSeekV41MultiPoolKVState._hold",
    ),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.tensor_contract",
        "batchgen.models.deepseek.deepseekv41_flash.vision",
        "batchgen_kernels.ue8m0",
    ),
}

_E4M3 = torch.float8_e4m3fn
_E8M0 = torch.float8_e8m0fnu


def _groups(x, size):
    return F.pad(x.float(), (0, -x.size(-1) % size)).unflatten(-1, (-1, size))


def _e2m1(x):
    """Saturating E2M1, round-to-nearest even, lower channel in low nibble."""
    a = x.abs()
    code = (a > 0.25).byte()
    for mid in (0.75, 1.75, 3.5):
        code += a >= mid
    for mid in (1.25, 2.5, 5.0):
        code += a > mid
    code |= x.signbit().byte() << 3
    return code[..., ::2] | (code[..., 1::2] << 4)


def _unpack_e2m1(data):
    codes = torch.stack((data & 15, data >> 4), -1).flatten(-2)
    # Build the eight E2M1 levels on the input device. A host LUT copied
    # inside a captured forward would introduce a synchronous H2D transfer.
    mag = (codes & 7).float()
    values = torch.where(mag < 4, mag * 0.5, torch.where(mag == 7, 6, mag - 2))
    return torch.where(codes >= 8, -values, values)


@dataclass(frozen=True)
class QuantizedKV:
    """E4M3 rows or packed E2M1 bytes, with native one-byte scales."""

    data: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def window(cls, x):
        group = _groups(x, 32)
        scale = ceil_to_ue8m0(group.abs().amax(-1).clamp_min(1e-4) / 448)
        data = (group / scale.unsqueeze(-1)).clamp(-448, 448).to(_E4M3)
        return cls(data.flatten(-2)[..., : x.size(-1)], scale.to(_E8M0))

    @classmethod
    def fp4(cls, x, *, compressed):
        if x.size(-1) % 2:
            raise ValueError("packed FP4 requires an even head width")
        group = _groups(x, 16 if compressed else 32)
        amax = group.abs().amax(-1)
        if compressed:
            scale = (amax.clamp_min(6 * 2**-9) / 6).to(_E4M3)
        else:
            scale = ceil_to_ue8m0(amax.clamp_min(6 * 2**-126) / 6).to(_E8M0)
        data = _e2m1(group / scale.float().unsqueeze(-1)).flatten(-2)
        return cls(data[..., : x.size(-1) // 2], scale)

    def dequantize(self):
        size = 16 if self.scale.dtype == _E4M3 else 32
        data = (
            self.data.float()
            if self.data.dtype == _E4M3
            else _unpack_e2m1(self.data)
        )
        scale = self.scale.float().repeat_interleave(size, -1)
        return (data * scale[..., : data.size(-1)]).bfloat16()

    def prefix(self, length):
        return QuantizedKV(self.data[:, :length], self.scale[:, :length])

    def rows(self, rows):
        return QuantizedKV(self.data[rows], self.scale[rows])

    def write(self, start, delta, count):
        """One final write per physical slot, even for multi-wrap prefills."""
        lanes = torch.arange(max(0, count - self.data.size(1)), count)
        slots = (start + lanes) % self.data.size(1)
        for dst, src in ((self.data, delta.data), (self.scale, delta.scale)):
            dst.view(torch.uint8)[:, slots] = src.view(torch.uint8)[:, lanes]


@dataclass(frozen=True)
class CompressorTail:
    kv_state: torch.Tensor
    score_state: torch.Tensor


@dataclass
class _Chunk:
    """Temporary state for one forward. No references shared across requests."""

    state: DeepSeekV41MultiPoolKVState
    start: int
    length: int
    rows: slice
    window_kv: dict[int, QuantizedKV] = field(default_factory=dict)
    compressed_kv: dict[int, QuantizedKV] = field(default_factory=dict)
    indexer_k: dict[int, QuantizedKV] = field(default_factory=dict)
    tails: dict[int, CompressorTail] = field(default_factory=dict)
    engram_history: torch.Tensor | None = None
    # Published by the latest source and read only within this forward.
    index_keys: torch.Tensor | None = None
    compressed: torch.Tensor | None = None
    indices: torch.Tensor | None = None
    candidates: torch.Tensor | None = None


def _per_row(value, batch_size, name):
    if isinstance(value, torch.Tensor):
        value = value.tolist()
    if type(value) is int:
        return (value,) * batch_size
    if (
        isinstance(value, (tuple, list))
        and len(value) == batch_size
        and all(type(n) is int for n in value)
    ):
        return tuple(value)
    raise ValueError(f"expected an integer {name} or one per batch row")


class DeepSeekV41MultiPoolKVState:
    """One batch with independent accepted lengths, sharing physical pools.

    By default a successful stage commits its entire input. Call snapshot()
    before verify to hold its writes until commit(n_accepted) or rollback().
    A failed stage rolls back the snapshot. Only projected deltas are staged.
    The scalar position becomes a tuple when the rows diverge. Either form
    can be passed directly as the next start_pos. Short tails are right-padded
    and their valid lengths follow from each position.
    """

    def __init__(self, config, batch_size=1, max_seq_len=None):
        c = self.config = BackboneConfig.from_config(config)
        self.batch_size = batch_size
        self.max_seq_len = (
            c.max_position_embeddings if max_seq_len is None else max_seq_len
        )
        if (
            batch_size < 1
            or not 0 < self.max_seq_len <= c.max_position_embeddings
        ):
            raise ValueError("invalid batch size or context length")
        self.positions = (0,) * batch_size
        self._pending = None
        self._hold = False
        self.engram_history = torch.empty(batch_size, 0, dtype=torch.long)
        self.window_kv = {}
        self.compressed_kv = {}
        self.indexer_k = {}
        self.tails = {}
        for i in range(c.num_hidden_layers):
            shape = (batch_size, c.sliding_window)
            self.window_kv[i] = QuantizedKV(
                torch.zeros(*shape, c.head_dim, dtype=_E4M3),
                torch.ones(*shape, (c.head_dim + 31) // 32, dtype=_E8M0),
            )
        for i in c.kv_source_layer_ids:
            ratio = c.compress_ratios[i]
            shape = (batch_size, self.max_seq_len // ratio)
            # The uncommitted suffix is never read. Reserve it without touching it.
            self.compressed_kv[i] = QuantizedKV(
                torch.empty(*shape, c.head_dim // 2, dtype=torch.uint8),
                torch.empty(*shape, (c.head_dim + 15) // 16, dtype=_E4M3),
            )
            self.indexer_k[i] = QuantizedKV(
                torch.empty(*shape, c.index_head_dim // 2, dtype=torch.uint8),
                torch.empty(*shape, (c.index_head_dim + 31) // 32, dtype=_E8M0),
            )
            if ratio > 1:
                empty = torch.empty(
                    batch_size, 0, c.head_dim, dtype=torch.float32
                )
                self.tails[i] = CompressorTail(empty, empty)

    @property
    def position(self):
        if len(set(self.positions)) == 1:
            return self.positions[0]
        return self.positions

    @property
    def verifying(self):
        return self._hold

    def snapshot(self):
        if self._hold or self._pending is not None:
            raise RuntimeError("unresolved KV transaction")
        self._hold = True
        return self

    @contextmanager
    def stage(self, x, start_pos):
        """Open a single, common-position chunk for standalone components."""
        with self.stage_batch(x, start_pos) as steps:
            if len(steps) != 1:
                raise ValueError("use stage_batch for different row positions")
            yield steps[0]

    @contextmanager
    def stage_batch(self, x, start_pos):
        """Keep aligned batches together. After divergent accepts use row views."""
        if self._pending is not None:
            raise RuntimeError("unresolved KV transaction")
        try:
            starts = _per_row(start_pos, self.batch_size, "start position")
            if (
                starts != self.positions
                or x.size(0) != self.batch_size
                or x.size(1) < 1
                or max(starts) + x.size(1) > self.max_seq_len
            ):
                raise ValueError(
                    "invalid batch or non-contiguous history interval"
                )
            if len(set(starts)) == 1:
                steps = (_Chunk(self, starts[0], x.size(1), slice(None)),)
            else:
                steps = tuple(
                    _Chunk(self, start, x.size(1), slice(i, i + 1))
                    for i, start in enumerate(starts)
                )
            self._pending = steps
            yield steps
        except BaseException:
            self.rollback()
            raise
        # Drop dense, per-forward views before waiting for acceptance.
        for step in steps:
            step.index_keys = step.compressed = None
            step.indices = step.candidates = None
        if not self._hold:
            self.commit(x.size(1))

    def rollback(self):
        self._pending = None
        self._hold = False

    def commit(self, n_accepted):
        """Apply a common prefix or DSpark's per-row counts, including bonus."""
        steps = self._pending
        if steps is None:
            raise RuntimeError("no staged KV")
        counts = _per_row(n_accepted, self.batch_size, "accepted prefix")
        if any(not 0 <= n <= steps[0].length for n in counts):
            raise ValueError("invalid accepted prefix")
        if any(counts):
            self._write_prefixes(steps, counts)
            self.positions = tuple(
                pos + n for pos, n in zip(self.positions, counts)
            )
        self.rollback()

    def _write_prefixes(self, steps, counts):
        kv = {i: [] for i in steps[0].tails}
        scores = {i: [] for i in kv}
        history = []
        for row, n in enumerate(counts):
            step, local = (
                (steps[0], row) if len(steps) == 1 else (steps[row], 0)
            )
            dst, src = slice(row, row + 1), slice(local, local + 1)
            for pool, deltas in (
                (self.window_kv, step.window_kv),
                (self.compressed_kv, step.compressed_kv),
                (self.indexer_k, step.indexer_k),
            ):
                for i, delta in deltas.items():
                    ratio = (
                        1
                        if pool is self.window_kv
                        else self.config.compress_ratios[i]
                    )
                    first = step.start // ratio
                    count = (step.start + n) // ratio - first
                    if count:
                        pool[i].rows(dst).write(first, delta.rows(src), count)
            for i, tail in step.tails.items():
                ratio = self.config.compress_ratios[i]
                end = step.start % ratio + n
                start = end - end % ratio
                kv[i].append(tail.kv_state[local, start:end])
                scores[i].append(tail.score_state[local, start:end])
            if step.engram_history is not None:
                end = step.engram_history.size(1) - step.length + n
                first = max(0, end + 1 - self.config.engram_max_ngram_size)
                history.append(step.engram_history[local, first:end])
        pad = nn.utils.rnn.pad_sequence
        for i in kv:
            self.tails[i] = CompressorTail(
                pad(kv[i], batch_first=True),
                pad(scores[i], batch_first=True, padding_value=-torch.inf),
            )
        if history:
            self.engram_history = pad(
                history, batch_first=True, padding_value=-1
            )


def fp32_linear(x, weight, *, prefill=False):
    """Match the batched prefill or single-step decode BLAS reduction.

    Changing the row count can change the reduction tree, which can change
    the raw compressor tail, a BF16 HC residual, or an expert selection.
    """
    weight = weight.float()
    if prefill:
        return F.linear(x.float(), weight)
    # A slice across batch rows can still have the stride of the full chunk.
    return torch.cat(
        [F.linear(row.contiguous(), weight) for row in x.float().split(1, -2)],
        dim=-2,
    )


class BlockProjection(nn.Module):
    """FP8 activations times E4M3 blocks or packed E2M1 rows, accumulated in FP32."""

    def __init__(self, width, rows, *, packed=False):
        super().__init__()
        self.packed = packed
        if packed:
            if width % 2:
                raise ValueError("FP4 requires an even input width")
            weight = torch.randint(256, (rows, width // 2), dtype=torch.uint8)
        else:
            weight = (
                torch.empty(rows, width, dtype=torch.float32)
                .uniform_(-4, 4)
                .to(_E4M3)
            )
        # Initialise small, usable reference models. A checkpoint binds these
        # tensors on meta, without allocating a dense copy of the experts.
        exponent = -math.ceil(math.log2(4 * math.sqrt(width)))
        groups = rows if packed else (rows + 31) // 32
        self.weight = nn.Buffer(weight)
        self.scale = nn.Buffer(
            torch.full((groups, (width + 31) // 32), 2.0**exponent, dtype=_E8M0)
        )

    def forward(self, x):
        # Group scales are exact powers of two. Keep the kernel's independent
        # partial dot products and accumulate them in increasing K order.
        a = round_fp8_groups(x).float()
        scales = decode_ue8m0(self.scale)
        if self.packed:
            w = _unpack_e2m1(self.weight.view(torch.uint8))
        else:
            w = self.weight.float()
            scales = scales.repeat_interleave(32, 0)[: w.size(0)]
        out = torch.zeros(*x.shape[:-1], w.size(0), dtype=torch.float32)
        for act, weight, scale in zip(
            a.split(32, -1), w.split(32, -1), scales.T, strict=True
        ):
            out += F.linear(act, weight) * scale
        return out.bfloat16()


def rotary(x, positions, config, *, compressed, inverse=False):
    """Interleaved pairs in the last rotary channels, with YaRN on CSA2 layers."""
    d = config.qk_rope_head_dim
    base = config.compress_rope_theta if compressed else config.rope_theta
    channels = torch.arange(0, d, 2, dtype=torch.float32, device=x.device)
    freq = 1.0 / (base ** (channels / d))
    if compressed and config.original_seq_len > 0:

        def boundary(beta):
            turns = config.original_seq_len / (beta * 2 * math.pi)
            return d * math.log(turns) / (2 * math.log(base))

        lo = max(0, math.floor(boundary(config.beta_fast)))
        hi = min(d - 1, math.ceil(boundary(config.beta_slow)))
        ramp = (channels * 0.5 - lo) / max(
            hi - lo, 1e-3
        )
        smooth = 1 - ramp.clamp(0, 1)
        freq = freq / config.rope_factor * (1 - smooth) + freq * smooth
    angle = positions.float()[..., None] * freq
    phase = torch.polar(torch.ones_like(angle), angle)
    if x.ndim == 4:
        phase = phase.unsqueeze(-2)
    pairs = torch.view_as_complex(x[..., -d:].float().unflatten(-1, (-1, 2)))
    rotated = torch.view_as_real(pairs * (phase.conj() if inverse else phase))
    return torch.cat((x[..., :-d], rotated.flatten(-2).to(x.dtype)), -1)


class DeepSeekV41Compressor(nn.Module):
    """Produce normalized, unrotated latents; preserve unfinished FP32 pairs."""

    def __init__(self, config, layer_id):
        super().__init__()
        c = BackboneConfig.from_config(config)
        if layer_id not in c.kv_source_layer_ids:
            raise ValueError("only a KV source owns a compressor")
        self.layer_id = layer_id
        self.compress_ratio = c.compress_ratios[layer_id]
        pair = self.compress_ratio > 1
        self.norm = RMSNorm(c.head_dim, c.rms_norm_eps)
        self.wkv = nn.Linear(
            c.hidden_size,
            c.head_dim,
            False,
            dtype=torch.float32 if pair else torch.bfloat16,
        )
        if pair:
            self.wgate = nn.Linear(
                c.hidden_size, c.head_dim, False, dtype=torch.float32
            )

    def forward(self, x, chunk):
        r = self.compress_ratio
        if r == 1:
            return self.norm(self.wkv(x))
        old = chunk.state.tails[self.layer_id]

        kv = torch.cat(
            (
                old.kv_state[chunk.rows, : chunk.start % r],
                fp32_linear(x, self.wkv.weight, prefill=chunk.start == 0),
            ),
            1,
        )
        scores = torch.cat(
            (
                old.score_state[chunk.rows, : chunk.start % r],
                fp32_linear(x, self.wgate.weight, prefill=chunk.start == 0),
            ),
            1,
        )
        chunk.tails[self.layer_id] = CompressorTail(kv, scores)
        count = kv.size(1) // r
        if count == 0:
            return None
        values = kv[:, : count * r].unflatten(1, (count, r))
        weights = scores[:, : count * r].unflatten(1, (count, r)).softmax(2)
        return self.norm((values * weights).sum(2).bfloat16())


def select_candidate_blocks(logits, compress_lens, topk_blocks, block_size):
    """Pool by block max and always reserve the query's newest reachable block."""
    width = logits.size(-1)
    if not width:
        return torch.zeros_like(logits, dtype=torch.bool)
    masked = logits.masked_fill(
        torch.arange(width, device=logits.device) >= compress_lens, -torch.inf
    )
    blocks = F.pad(masked, (0, -width % block_size), value=-torch.inf)
    scores = blocks.unflatten(-1, (-1, block_size)).amax(-1)
    last = (compress_lens - 1) // block_size
    ids = torch.arange(scores.size(-1), device=logits.device)
    scores.masked_fill_(ids == last, torch.inf)
    top = scores.topk(min(topk_blocks, scores.size(-1)), -1)
    keep = torch.zeros_like(scores, dtype=torch.bool)
    keep.scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, -1)[..., :width]


class DeepSeekV41Indexer(nn.Module):
    """Compute new index keys at KV sources and re-score them at index sources."""

    def __init__(self, config, layer_id):
        super().__init__()
        c = self.config = BackboneConfig.from_config(config)
        if layer_id not in c.index_source_layer_ids:
            raise ValueError("not an index source")
        self.layer_id = layer_id
        self.ratio = c.compress_ratios[layer_id]
        self.owns_k = layer_id in c.kv_source_layer_ids
        self.wq_b = BlockProjection(
            c.q_lora_rank, c.index_n_heads * c.index_head_dim
        )
        self.weights_proj = nn.Linear(
            c.hidden_size, c.index_n_heads, False, dtype=torch.bfloat16
        )
        if self.owns_k:
            self.wk = nn.Linear(
                c.head_dim, c.index_head_dim, False, dtype=torch.bfloat16
            )
            self.k_norm = RMSNorm(c.index_head_dim, c.rms_norm_eps)

    def _rank(self, scores, lengths, candidates):
        c = self.config
        if self.layer_id == c.candidate_source_layer_id:
            candidates = select_candidate_blocks(
                scores, lengths, c.candidate_topk_blocks, c.candidate_block_size
            )
        elif 0 <= c.candidate_source_layer_id < self.layer_id:
            scores = scores.masked_fill(~candidates, -torch.inf)
        k = min(c.index_topk, scores.size(-1))
        # Match the reference order: mask scores, topk, sort by position,
        # then discard causal padding. The released block budget always
        # admits at least k live keys once candidate filtering is active.
        idx = scores.topk(k, -1, sorted=False).indices.sort(-1).values
        return idx.masked_fill(idx >= lengths, -1).int(), candidates

    def select(self, scores, chunk):
        """Preserve topk tie breaking by matching the reference row width.

        Initial prefill uses the masked full score matrix. During verify,
        even padding a row with -inf can change which tied keys topk picks
        relative to decoding the same prefix one token at a time.
        """
        width = scores.size(-1)
        if chunk.start == 0:
            lengths = torch.arange(1, chunk.length + 1)[:, None] // self.ratio
            scores = scores.masked_fill(
                torch.arange(width) >= lengths, -torch.inf
            )
            result, chunk.candidates = self._rank(
                scores, lengths, chunk.candidates
            )
            return result

        k = min(self.config.index_topk, width)
        result = torch.full((*scores.shape[:-1], k), -1, dtype=torch.int32)
        source = self.layer_id == self.config.candidate_source_layer_id
        if source:
            chunk.candidates = torch.zeros_like(scores, dtype=torch.bool)
        for j in range(chunk.length):
            length = (chunk.start + j + 1) // self.ratio
            mask = (
                None
                if chunk.candidates is None
                else chunk.candidates[:, j, :length]
            )
            idx, keep = self._rank(scores[:, j, :length], length, mask)
            result[:, j, : idx.size(-1)] = idx
            if source:
                chunk.candidates[:, j, :length] = keep
        return result

    def forward(self, x, qr, latent, chunk):
        c = self.config
        first = chunk.start // self.ratio
        if self.owns_k:
            keys = (
                chunk.state.indexer_k[self.layer_id]
                .rows(chunk.rows)
                .prefix(first)
                .dequantize()
            )
            if latent is not None:
                k = self.k_norm(self.wk(latent))
                positions = (first + torch.arange(k.size(1))) * self.ratio
                k = rotary(k, positions, c, compressed=True)
                newest = QuantizedKV.fp4(k, compressed=False)
                chunk.indexer_k[self.layer_id] = newest
                keys = torch.cat((keys, newest.dequantize()), 1)
            chunk.index_keys = keys
        if chunk.index_keys.size(1) == 0:
            return torch.empty(*x.shape[:2], 0, dtype=torch.int32)
        q = self.wq_b(qr).unflatten(-1, (c.index_n_heads, c.index_head_dim))
        q = rotary(
            q, chunk.start + torch.arange(chunk.length), c, compressed=True
        )
        q = QuantizedKV.fp4(q, compressed=False).dequantize()
        weight = self.weights_proj(x) * (
            c.index_head_dim**-0.5 * c.index_n_heads**-0.5
        )
        dots = torch.einsum("bshd,btd->bsht", q, chunk.index_keys)
        scores = (dots.relu() * weight.unsqueeze(-1)).sum(2)
        return self.select(scores, chunk)


def sparse_attention(q, kv, sink, indices):
    """Online softmax in 64-key tiles. The sink has a logit and no value."""
    if not indices.size(-1):
        return torch.zeros_like(q, dtype=torch.bfloat16)
    maximum = q.new_full((*q.shape[:-1], 1), -1e30, dtype=torch.float32)
    total = torch.zeros_like(maximum)
    out = torch.zeros_like(q, dtype=torch.float32)
    batch = torch.arange(q.size(0), device=q.device)[:, None, None]
    for idx in indices.split(64, dim=-1):
        values = kv[batch, idx.clamp_min(0)].float()
        score = q.float() @ values.transpose(-1, -2) * q.size(-1) ** -0.5
        score.masked_fill_(idx.unsqueeze(-2) < 0, -torch.inf)
        new_max = torch.maximum(maximum, score.amax(-1, keepdim=True))
        factor = (maximum - new_max).exp()
        p = (score - new_max).exp()
        # The value product rounds unnormalised probabilities, the sum does not.
        out = out * factor + p.bfloat16().float() @ values
        total = total * factor + p.sum(-1, keepdim=True)
        maximum = new_max
    return (
        out / (total + (sink[None, None, :, None] - maximum).exp())
    ).bfloat16()


class DeepSeekV41CSA2Attention(nn.Module):
    """Window attention plus the most recent compressed KV and index selection."""

    def __init__(self, config, layer_id):
        super().__init__()
        c = self.config = BackboneConfig.from_config(config)
        self.layer_id = layer_id
        self.ratio = c.compress_ratios[layer_id]
        self.attn_sink = nn.Parameter(
            torch.zeros(c.num_attention_heads, dtype=torch.float32)
        )
        width = c.num_attention_heads * c.head_dim
        self.wq_a = BlockProjection(c.hidden_size, c.q_lora_rank)
        self.q_norm = RMSNorm(c.q_lora_rank, c.rms_norm_eps)
        self.wq_b = BlockProjection(c.q_lora_rank, width)
        self.wkv = BlockProjection(c.hidden_size, c.head_dim)
        self.kv_norm = RMSNorm(c.head_dim, c.rms_norm_eps)
        self.wo_a = nn.Linear(
            width // c.o_groups,
            c.o_groups * c.o_lora_rank,
            bias=False,
            dtype=torch.bfloat16,
        )
        self.wo_b = BlockProjection(c.o_groups * c.o_lora_rank, c.hidden_size)
        self.compressor = (
            DeepSeekV41Compressor(c, layer_id)
            if layer_id in c.kv_source_layer_ids
            else None
        )
        self.indexer = (
            DeepSeekV41Indexer(c, layer_id)
            if layer_id in c.index_source_layer_ids
            else None
        )

    def _window(self, kv, chunk):
        # Read the previous live suffix in chronological order BEFORE any
        # overwrites. Every subsequent query advances its own window by one.
        win = self.config.sliding_window
        delta = QuantizedKV.window(kv)
        chunk.window_kv[self.layer_id] = delta
        rows = delta.dequantize()
        if chunk.start:
            old = (
                chunk.state.window_kv[self.layer_id]
                .rows(chunk.rows)
                .dequantize()
            )
            slots = (
                torch.arange(max(0, chunk.start - win + 1), chunk.start) % win
            )
            rows = torch.cat((old.index_select(1, slots), rows), 1)
            end = len(slots) + torch.arange(chunk.length)[:, None]
            idx = end - win + 1 + torch.arange(win)
            idx.clamp_min_(-1)
        else:
            end = torch.arange(chunk.length)[:, None]
            # Compressed keys must start at the same column for every suffix.
            # Moving them between online softmax tiles changes BF16 rounding.
            width = win if self.ratio else min(win, chunk.length)
            idx = (end - win + 1).clamp_min(0) + torch.arange(width)
            idx.masked_fill_(idx > end, -1)
        return rows, idx.int().expand(kv.size(0), -1, -1)

    def _compressed(self, x, qr, chunk):
        latent = (
            self.compressor(x, chunk) if self.compressor is not None else None
        )
        if self.indexer is not None:
            # Index keys are projected from the pre-RoPE latent.
            chunk.indices = self.indexer(x, qr, latent, chunk)
        if self.compressor is not None:
            first = chunk.start // self.ratio
            old = (
                chunk.state.compressed_kv[self.layer_id]
                .rows(chunk.rows)
                .prefix(first)
            )
            chunk.compressed = old.dequantize()
            if latent is not None:
                pos = (first + torch.arange(latent.size(1))) * self.ratio
                rotated = rotary(latent, pos, self.config, compressed=True)
                delta = QuantizedKV.fp4(rotated, compressed=True)
                chunk.compressed_kv[self.layer_id] = delta
                chunk.compressed = torch.cat(
                    (chunk.compressed, delta.dequantize()), 1
                )
        return chunk.compressed, chunk.indices

    def _attend(self, q, kv, idx, chunk):
        c = self.config
        # Before top-k saturates, padding shorter rows with -1 changes the
        # last tile's FP32 reduction on CPU. Reproduce each decode width.
        if chunk.start and chunk.length > 1 and self.ratio:
            first = (chunk.start + 1) // self.ratio
            if first < c.index_topk:
                rows = []
                for j in range(chunk.length):
                    visible = (chunk.start + j + 1) // self.ratio
                    width = c.sliding_window + min(visible, c.index_topk)
                    rows.append(
                        sparse_attention(
                            q[:, j : j + 1],
                            kv,
                            self.attn_sink,
                            idx[:, j : j + 1, :width],
                        )
                    )
                return torch.cat(rows, 1)
        return sparse_attention(q, kv, self.attn_sink, idx)

    def forward(self, x, chunk):
        c = self.config
        pos = chunk.start + torch.arange(chunk.length)
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (c.num_attention_heads, c.head_dim))
        q = rotary(q, pos, c, compressed=bool(self.ratio))
        kv = rotary(
            self.kv_norm(self.wkv(x)), pos, c, compressed=bool(self.ratio)
        )
        kv, idx = self._window(kv, chunk)
        if self.ratio:
            compressed, selected = self._compressed(x, qr, chunk)
            offset = torch.where(selected < 0, -1, selected + kv.size(1))
            kv = torch.cat((kv, compressed), 1)
            idx = torch.cat((idx, offset), -1)
        out = self._attend(q, kv, idx, chunk)
        out = rotary(out, pos, c, compressed=bool(self.ratio), inverse=True)
        grouped = out.reshape(*x.shape[:2], c.o_groups, -1)
        weight = self.wo_a.weight.view(c.o_groups, c.o_lora_rank, -1)
        out = torch.einsum("bsgd,grd->bsgr", round_fp8_groups(grouped), weight)
        return self.wo_b(out.flatten(2))
