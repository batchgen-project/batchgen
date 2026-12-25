"""Paged V4.1 CSA2. Verify reads a committed prefix plus private token deltas."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)

from batchgen_kernels.ue8m0 import round_fp8_groups

from .csa2 import QuantizedKV, fp32_linear, sparse_attention
from .csa2 import rotary as reference_rotary
from .serving_ep8 import all_reduce_tp, tp_ar_buffer
from .serving_kv import (
    SidePages,
    _sm90_flash_mla_ops,
    convert_compressed_288_pages_to_v4,
    convert_window_528_pages_to_v4,
    quantize_bf16_to_v4_parts,
    scatter_v4_rows,
)
from .serving_mxfp8 import (
    _use_mn_fp32,
    act_quant_fp8_ue8m0,
    fp8_block32_gemm,
    mxfp8_linear,
)

MODULE_CONTRACT = {
    "purpose": "Run paged window and compressed attention and publish only accepted CSA2 rows.",
    "state_lifetime": ("phase", "round"),
    "owned_mutable_state": (
        "CSA2Batch.window",
        "CSA2Batch.staged_window",
        "CSA2Batch.compressed",
        "CSA2Batch.keys",
        "CSA2Batch.tails",
        "CSA2Batch._side_sources",
        "CSA2Batch.history",
        "CSA2Batch.prior_history",
        "CSA2Batch.prior_tails",
        "CSA2Batch.groups",
        "CSA2Batch.token_pages",
        "CSA2Batch.source",
        "CSA2Batch.indices",
        "CSA2Batch.v4_q_buf",
        "CSA2Batch._v4_win_idx",
        "CSA2Batch._v4_ext_idx",
        "CSA2Batch._packed_v4",
        "CSA2Batch._packed_idx_fp8",
        "CSA2Batch._v4_win_write_rows",
        "sink._dsv41_v4_sink",
        "CSA2Batch.candidates",
        "CSA2Batch.resolved",
    ),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.csa2",
        "batchgen.models.deepseek.deepseekv41_flash.serving_kv",
        "batchgen.models.deepseek.deepseekv41_flash.serving_ep8",
        "batchgen.models.deepseek.deepseekv41_flash.serving_mxfp8",
        "batchgen_kernels.triton.dsv41_csa2",
        "batchgen_kernels.triton.dsv41_microops",
        "batchgen_kernels.triton.dsv41_mxfp8",
        "batchgen_kernels.ue8m0",
        "deep_gemm",
    ),
}


def rms(x, weight, eps):
    if x.is_cuda:
        from batchgen_kernels.triton.dsv41_microops import dsv41_rms_norm

        return dsv41_rms_norm(x.contiguous(), weight, eps)
    h = x.float()
    return (h * torch.rsqrt(h.square().mean(-1, True) + eps) * weight.float()).to(x.dtype)


def _rope_params(c, compressed):
    return {
        "base": c.compress_rope_theta if compressed else c.rope_theta,
        "original_seq_len": c.original_seq_len,
        "rope_factor": c.rope_factor,
        "beta_fast": c.beta_fast,
        "beta_slow": c.beta_slow,
        "rotary_dim": c.qk_rope_head_dim,
    }


def rotary(x, positions, c, *, compressed, inverse=False, pad_heads=None, out=None, zero_pad=True):
    """CUDA can zero-pad heads in the same launch. CPU never pads."""
    if not x.is_cuda:
        return reference_rotary(x, positions, c, compressed=compressed, inverse=inverse)
    from batchgen_kernels.triton.dsv41_microops import dsv41_rotary

    return dsv41_rotary(
        x.contiguous(), positions, compressed=compressed, inverse=inverse,
        pad_heads=pad_heads, out=out, zero_pad=zero_pad, **_rope_params(c, compressed),
    )


def linear(x, weights, name, *, out=None):
    args = x.contiguous(), weights[name + ".weight"], weights[name + ".scale"]
    return mxfp8_linear(*args) if out is None else mxfp8_linear(*args, out=out)


def _project_q_kv(x, weights):
    if "wqkv_a.weight" in weights:
        qkv = linear(x, weights, "wqkv_a")
        return qkv.split((weights["q_norm.weight"].size(0), weights["kv_norm.weight"].size(0)), dim=-1)
    if not x.is_cuda:
        return linear(x, weights, "wq_a"), linear(x, weights, "wkv")
    xa, xsa = act_quant_fp8_ue8m0(x.contiguous())
    return (
        fp8_block32_gemm(xa, xsa, weights["wq_a.weight"], weights["wq_a.scale"]),
        fp8_block32_gemm(xa, xsa, weights["wkv.weight"], weights["wkv.scale"]),
    )


def pack(kv):
    return torch.cat((kv.data.view(torch.uint8), kv.scale.view(torch.uint8)), -1)


def unpack(raw, dim, kind):
    width = dim if kind == "window" else dim // 2
    data = raw[..., :width]
    if kind == "window":
        data = data.view(torch.float8_e4m3fn)
    dtype = torch.float8_e4m3fn if kind == "compressed" else torch.float8_e8m0fnu
    return QuantizedKV(data, raw[..., width:].view(dtype)).dequantize()


def _physical(table, positions, page_size, ratio):
    """Translate raw (last contributing token) positions into packed rows."""
    columns = (positions // page_size).clamp(0, table.size(1) - 1)
    page = table.gather(1, columns.flatten(1)).view_as(positions)
    return page * (page_size // ratio) + positions.remainder(page_size) // ratio


def _rope_positions(positions):
    """RoPE follows projection rows [B, Q], including a packed [1, T] row."""
    return positions.unsqueeze(0) if positions.ndim == 1 else positions


@dataclass
class CSA2Batch:
    """One sequence interval per row. Projection and indexing are CUDA tensor ops.

    `starts` is the number of committed tokens, `widths` is the maximum
    permitted write count. Zero-width graph padding has no page leases.
    """

    config: object
    starts: torch.Tensor
    widths: torch.Tensor
    width: int
    context: int
    table: torch.Tensor
    pages: object
    primary: list | None
    host_table: torch.Tensor
    host: object
    prefill: bool = False
    offload: object = None
    window_ptrs: torch.Tensor | None = None
    publish_host: bool = True
    slots: torch.Tensor | None = None
    varlen_prefill: bool = False

    @classmethod
    def packed(cls, config, starts_list, counts_list, table, pages, window,
               host_table, host, offload, parents=None):
        device = table.device
        parents = [-1] * len(starts_list) if parents is None else parents
        ends = [s + n for s, n in zip(starts_list, counts_list, strict=True)]
        if not ends or min(counts_list) < 1 or len(parents) != len(ends):
            raise ValueError("invalid packed CSA2 rows")
        for i, parent in enumerate(parents):
            if parent != -1 and not (0 <= parent < i and ends[parent] == starts_list[i]
                                     and starts_list[i] % pages.page_size == 0):
                raise ValueError("expected a preceding complete prefix segment")
        starts = torch.tensor(starts_list, device=device)
        widths = torch.tensor(counts_list, device=device)
        batch = cls(config, starts, widths, max(counts_list), max(ends),
                    table.int().contiguous(), pages, window, host_table, host,
                    prefill=True, offload=offload, varlen_prefill=True)
        batch.parents = parents
        batch.starts_list, batch.counts_list = starts_list, counts_list
        batch.cu_seqlens_q = F.pad(widths.cumsum(0), (1, 0))
        total = sum(counts_list)
        rows = torch.arange(len(starts), device=device).repeat_interleave(widths, output_size=total)
        batch.row_of_tok = rows.int()
        batch.positions = (torch.arange(total, device=device)
                           + (starts - batch.cu_seqlens_q[:-1])[rows]).int()
        restored = starts.masked_fill(torch.tensor(parents, device=device) >= 0, 0)
        batch.prior_history, batch.prior_tails = pages.read_state(batch.table, restored)
        batch.token_pages = batch.table[rows, batch.positions // pages.page_size].long()
        # Static indices avoid dynamic boolean compaction on the GPU.
        offset = 0
        pairs = []
        for start, n in zip(starts_list, counts_list, strict=True):
            pairs.extend(range(offset + 1 - start % 2, offset + n, 2))
            offset += n
        batch.groups[2] = torch.tensor(pairs, device=device, dtype=torch.long)
        batch.groups[1] = torch.arange(total, device=device)
        return batch

    def __post_init__(self):
        if self.width < 1 or self.context < 1 or self.width > self.context:
            raise ValueError("invalid CSA2 interval")
        if (
            self.starts.ndim != 1
            or self.widths.shape != self.starts.shape
            or self.table.ndim != 2 or self.table.size(0) != len(self.starts)
            or self.host_table.shape != self.table.shape
            or self.table.size(1) * self.pages.page_size < self.context
            or self.pages.page_size != self.host.page_size
            or any(
                t.device != self.starts.device or t.dtype not in (torch.int32, torch.int64)
                for t in (self.starts, self.widths, self.table, self.host_table)
            )
        ):
            raise ValueError("inconsistent CSA2 page metadata")
        self.starts = self.starts.long()
        self.widths = self.widths.long()
        torch._assert_async(
            ((self.starts >= 0) & (self.widths >= 0) & (self.widths <= self.width)
             & (self.starts + self.widths <= self.context)).all(),
            "V4.1 interval exceeds its planned context",
        )
        self.lanes = torch.arange(self.width, device=self.starts.device)
        pages = torch.arange(self.table.size(1), device=self.starts.device)
        required = (pages * self.pages.page_size < (self.starts + self.widths)[:, None])
        required = required & (self.widths[:, None] > 0)
        host_required = required
        if self.varlen_prefill:
            host_required = required & ((pages + 1) * self.pages.page_size > self.starts[:, None])
        for mapping, count, used in (
            (self.table, self.host.count if self.prefill and not self.varlen_prefill
             else self.pages.count - 1, required),
            (self.host_table, self.host.count, host_required),
        ):
            torch._assert_async(
                (~used | ((mapping >= 0) & (mapping < count))).all(),
                "missing or invalid V4.1 page",
            )
        if not self.varlen_prefill:
            self.positions = self.starts[:, None] + self.lanes
        self.window, self.compressed, self.keys, self.tails = {}, {}, {}, {}
        self.prior_history = self.prior_tails = None
        self.groups = {} if self.varlen_prefill else None
        self.token_pages = None
        self._side_sources = None
        self.staged_window = None
        if self.window_ptrs is not None:
            self.staged_window = self.primary[0].new_empty(
                (len(self.primary), len(self.starts), self.width, self.primary[0].size(1))
            )
        self.source = self.indices = self.candidates = self.history = None
        self.v4_window = None if self.prefill else getattr(self.pages, "v4_window", None)
        self.v4_compressed = getattr(self.pages, "v4_compressed", None)
        self.v4_meta_cache = getattr(self.pages, "v4_meta_cache", None)
        self._packed_v4 = None
        self._packed_idx_fp8 = None
        # Sparse V4 decode metadata, shared by all layers that can reuse it.
        self.v4_q_buf = None if self.prefill else getattr(self.pages, "v4_q_buf", None)
        self._v4_win_idx = self._v4_ext_idx = self._v4_win_write_rows = None
        self.resolved = False

    def store_v4(self, pool, src, counts, kind, ratio=None, *, window_out=None):
        """Publish live interval tokens as V4 rows. `ratio=None` is the window.

        CUDA quantizes, indexes and scatters in one launch and skips dead
        lanes. CPU writes dead lanes to the scratch rows of the eager path.
        """
        window = ratio is None
        ring = window and self.slots is not None
        if src.is_cuda:
            from batchgen_kernels.triton.dsv41_microops import dsv41_v4_publish

            return dsv41_v4_publish(
                src, pool, self.starts, counts, kind=kind, ratio=ratio or 1,
                table=None if ring else self.table, slots=self.slots if ring else None,
                window_out=window_out,
            )
        rows = self.v4_win_rows(counts) if window else self.v4_rows(counts, ratio)
        if kind == "window":
            convert_window_528_pages_to_v4(src, pool, rows)
        elif kind == "compressed":
            convert_compressed_288_pages_to_v4(src, pool, rows)
        else:
            scatter_v4_rows(pool, rows, *quantize_bf16_to_v4_parts(src))
        return None

    def v4_win_rows(self, counts):
        live = self.lanes < counts[:, None]
        if self.slots is not None:
            ring_page = self.slots[:, None] * 3 + (self.positions // 64) % 3
            rows = ring_page * 64 + (self.positions % 64)
            return rows.masked_fill(~live, 0)
        rows = _physical(self.table, self.positions, 64, 1)
        return rows.masked_fill(~live, (self.pages.count - 1) * 64)

    def v4_rows(self, counts, ratio):
        live = (self.lanes < counts[:, None]) & (self.positions % ratio == ratio - 1)
        rows = _physical(self.table, self.positions, 64, ratio)
        return rows.masked_fill(~live, (self.pages.count - 1) * (64 // ratio))

    def read(self, pool, delta, positions, ratio=1):
        """Gather a visible row without first overwriting any old window slots."""
        shape = (-1,) + (1,) * (positions.ndim - 1)
        row = torch.arange(len(self.starts), device=positions.device).view(shape)
        relative = positions - self.starts.view(shape)
        new = delta[row, relative.clamp(0, self.width - 1)]
        if pool is None:
            return new
        old = _physical(self.table, positions, self.pages.page_size, ratio)
        # Native rows beyond a lease need not contain initialized page IDs.
        old = old.masked_fill((relative >= 0) | (self.widths.view(shape) == 0), 0)
        return torch.where((relative >= 0)[..., None], new, pool[old.clamp_min(0)])

    def _publish_side(self, target, table, counts, scratch):
        sp = getattr(target, "side_ptrs", None)
        if (
            not self.prefill
            and sp is not None
            and counts.is_cuda
            and (not self.compressed or all(i in self.compressed for i in sp["comp_layers"]))
            and (not self.tails or all(i in self.tails for i in sp["tail_layers"]))
        ):
            from batchgen_kernels.triton.dsv41_microops import (
                dsv41_side_kv_commit_all,
                dsv41_side_meta_commit_all,
            )

            # The GPU and mapped host pages share the same layer order.
            if self._side_sources is None:
                layers = sp["comp_layers"]
                self._side_sources = (
                    torch.stack([self.compressed[i] for i in layers]) if self.compressed else None,
                    torch.stack([self.keys[i] for i in layers]) if self.compressed else None,
                    torch.stack([self.tails[i] for i in sp["tail_layers"]]) if self.tails else None,
                )
            comp_src, idx_src, tail_src = self._side_sources
            if comp_src is not None:
                dsv41_side_kv_commit_all(
                    sp["compressed"], comp_src, sp["indexer"], idx_src, sp["ratios"],
                    table, self.starts, counts, target.page_size,
                )
            dsv41_side_meta_commit_all(
                sp["tails"], tail_src, target.history, self.history, target.lengths,
                table, self.starts, counts, target.page_size,
            )
            return

        p = target.page_size
        active = self.lanes < counts[:, None]
        for i in self.compressed:
            ratio = self.config.compress_ratios[i]
            live = active & (self.positions % ratio == ratio - 1)
            rows = _physical(table, self.positions, p, ratio)
            torch._assert_async(
                (~live | (rows >= 0)).all(), "missing V4.1 side page"
            )
            dest = rows.masked_fill(~live, scratch * (p // ratio)).flatten()
            for pool, values in (
                (target.compressed[i], self.compressed[i]),
                (target.indexer[i], self.keys[i]),
            ):
                pool.flatten(0, 1).index_copy_(
                    0, dest, values.masked_fill(~live[..., None], 0).flatten(0, 1)
                )
        SidePages.commit_metadata(
            target, table, self.starts, counts, self.history, self.tails or None,
            scratch=scratch, interval_width=self.width,
        )

    def commit(self, counts):
        if self.resolved:
            raise RuntimeError("CSA2 interval already resolved")
        if counts.shape != self.widths.shape or counts.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected one accepted integer count per CSA2 row")
        counts = counts.long()
        torch._assert_async(
            ((counts >= 0) & (counts <= self.widths)).all(),
            "accepted prefix exceeds bounded CSA2 interval",
        )
        if self.varlen_prefill:
            torch._assert_async((counts == self.widths).all(), "partial packed prefill")
            self._publish_packed()
            self.resolved = True
            return
        if not self.prefill:
            live = self.lanes < counts[:, None]
            rows = _physical(self.table, self.positions, self.pages.page_size, 1)
            torch._assert_async((~live | (rows >= 0)).all(), "missing V4.1 window page")
            if self.staged_window is not None:
                from batchgen_kernels.triton.dsv41_microops import (
                    dsv41_window_commit_all,
                )

                if len(self.window) != len(self.primary):
                    raise RuntimeError("incomplete V4.1 window staging")
                dsv41_window_commit_all(self.window_ptrs, self.staged_window, rows, live)
            else:
                dst = rows.masked_fill(~live, 0).flatten()
                for i, raw in self.window.items():
                    # The borrowed primary has no scratch row. A masked delta
                    # adds zero even if a live token owns physical row zero.
                    # Subtraction and addition are modulo 256 on the raw bytes.
                    pool = self.primary[i]
                    diff = raw.flatten(0, 1) - pool.index_select(0, dst)
                    pool.index_add_(0, dst, diff.masked_fill(~live.flatten()[:, None], 0))
            self._publish_side(self.pages, self.table, counts, self.pages.count - 1)
            if self.width > 1 and self.v4_window is not None:
                # Verify stages packed deltas. Publish only after acceptance.
                for i, raw in self.window.items():
                    self.store_v4(self.v4_window[i], raw, counts, "window")
                for i, raw in self.compressed.items():
                    self.store_v4(self.v4_compressed[i], raw, counts, "compressed",
                                  self.config.compress_ratios[i])
        if self.publish_host:
            self._publish_side(self.host.mapped, self.host_table, counts, self.host.scratch)
        self.resolved = True

    def _publish_packed(self):
        # HostPages accepts rectangular intervals. Slice views without padding
        # the packed activations to N * max(width).
        def payload(values, sl):
            return {i: raw[:, sl] for i, raw in values.items()}

        for row, sl, _ in _packed_rows(self):
            r = slice(row, row + 1)
            history = self.prior_history[r]
            tokens = (self.history[sl, -1] if self.history is not None
                      else history.new_full((self.counts_list[row],), -1))

            self.host.store_prefill_side_pages(
                self.host_table[r], self.starts[r], self.starts[r] + self.widths[r],
                torch.cat((history, tokens[None]), 1), payload(self.tails, sl),
                payload(self.compressed, sl), payload(self.keys, sl),
            )

    def decode_window(self, positions, active):
        """Snapshot committed bytes for the worker's one-token host append.

        A completed row may repeat its last position. Its graph lane processed
        a dummy token, so the host must receive the previous cache entry.
        """
        if not self.resolved or self.prefill or self.width != 1:
            raise RuntimeError("decode offload requires a resolved single-token step")
        rows = _physical(
            self.table, positions[:, None], self.pages.page_size, 1
        ).squeeze(1)
        limit = (self.pages.count - 1) * self.pages.page_size
        torch._assert_async(
            (~active | ((rows >= 0) & (rows < limit))).all(), "missing decode offload page"
        )
        if self.window_ptrs is not None:
            from batchgen_kernels.triton.dsv41_microops import (
                dsv41_decode_window_gather,
            )

            return dsv41_decode_window_gather(
                self.window_ptrs, rows, active, len(self.primary), self.primary[0].size(1)
            )
        rows = rows.masked_fill(~active, 0)
        snapshot = torch.stack([pool.index_select(0, rows) for pool in self.primary], 1)
        return snapshot.masked_fill_(~active[:, None, None], 0)

    def abort(self):
        if self.resolved:
            raise RuntimeError("CSA2 interval already resolved")
        self.resolved = True


def _compress(x, batch, weights, layer, ratio):
    c = batch.config
    weight = weights["compressor.wkv.weight"]
    if ratio == 1:
        latent = F.linear(x, weight)
    else:
        # Keep the raw FP32 pair candidates until the accepted prefix is known.
        kv = fp32_linear(x, weight, prefill=batch.prefill)
        gate = fp32_linear(x, weights["compressor.wgate.weight"], prefill=batch.prefill)
        raw = batch.tails[layer] = torch.stack((kv, gate), dim=2)
        if batch.varlen_prefill:
            left = raw.roll(1, dims=1)
            left.index_copy_(1, batch.cu_seqlens_q[:-1], batch.prior_tails[layer][None])
        else:
            if batch.prior_tails is None:
                starts = batch.starts.masked_fill(batch.widths == 0, 0)
                _, batch.prior_tails = batch.pages.read_state(batch.table, starts)
            left = torch.cat((batch.prior_tails[layer][:, None], raw[:, :-1]), dim=1)
        pair = torch.stack((left, raw), dim=2)
        latent = (pair[..., 0, :] * pair[..., 1, :].softmax(2)).sum(2).bfloat16()
    return rms(latent, weights["compressor.norm.weight"], c.rms_norm_eps)


def _publish_source(x, batch, w, layer, ratio):
    c = batch.config
    latent = _compress(x, batch, w, layer, ratio)
    # WK sees the unrotated latent. The rotation is at the group's first token.
    k = rms(F.linear(latent, w["indexer.wk.weight"]),
            w["indexer.k_norm.weight"], c.rms_norm_eps)
    pos = (_rope_positions(batch.positions) - ratio + 1).clamp_min(0)
    keys = rotary(k, pos, c, compressed=True)
    values = rotary(latent, pos, c, compressed=True)
    if batch.width == 1 and batch.v4_window is not None:
        batch.store_v4(batch.v4_compressed[layer], values, batch.widths, "bf16", ratio)
    if x.is_cuda:
        from batchgen_kernels.triton.dsv41_microops import (
            dsv41_quantize_fp4_pack,
        )

        batch.compressed[layer] = dsv41_quantize_fp4_pack(values, compressed=True)
        batch.keys[layer] = dsv41_quantize_fp4_pack(keys, compressed=False)
    else:
        batch.compressed[layer] = pack(QuantizedKV.fp4(values, compressed=True))
        batch.keys[layer] = pack(QuantizedKV.fp4(keys, compressed=False))
    if batch.varlen_prefill:
        tokens = batch.groups[ratio]
        p = batch.pages.page_size
        dst = batch.token_pages[tokens] * (p // ratio) + batch.positions[tokens] % p // ratio
        for pool, values in ((batch.pages.compressed, batch.compressed),
                             (batch.pages.indexer, batch.keys)):
            pool[layer].flatten(0, 1).index_copy_(0, dst, values[layer][0, tokens])
    batch.source = layer


def _candidate_blocks(scores, lengths, c):
    width = scores.size(-1)
    device = scores.device
    block = c.candidate_block_size
    padded = F.pad(scores, (0, -width % block), value=-torch.inf)
    blocks = padded.unflatten(-1, (-1, block)).amax(-1)
    newest = (lengths - 1) // block
    blocks.masked_fill_(
        torch.arange(blocks.size(-1), device=device) == newest, torch.inf
    )
    # Retain block IDs instead of a quadratic boolean mask across layers.
    return blocks.topk(min(c.candidate_topk_blocks, blocks.size(-1)), -1).indices


def rank_keys(scores, lengths, c, layer, candidates, *, premasked=False, key_ids=None, width=None):
    """Keep the newest reachable block. Filtering begins after the source."""
    if key_ids is not None:
        k = min(c.index_topk, scores.size(-1), width)
        values, slots = scores.topk(k, dim=-1, sorted=False)
        idx = key_ids.gather(-1, slots).masked_fill(values == -torch.inf, width)
        idx = idx.sort(-1).values
        return idx.masked_fill((idx >= lengths) | (idx >= width), -1), candidates
    width = scores.size(-1)
    device = scores.device
    ids = torch.arange(width, device=device)
    scores = scores.masked_fill(ids >= lengths, -torch.inf)
    block = c.candidate_block_size
    if layer == c.candidate_source_layer_id:
        candidates = _candidate_blocks(scores, lengths, c)
    elif not premasked and 0 <= c.candidate_source_layer_id < layer:
        if candidates is None:
            raise RuntimeError("missing CSA2 candidate source")
        keep = torch.zeros(
            *scores.shape[:-1], (width + block - 1) // block,
            dtype=torch.bool, device=device,
        )
        keep.scatter_(-1, candidates, True)
        scores = scores.masked_fill(~keep.repeat_interleave(block, -1)[..., :width], -torch.inf)
    k = min(c.index_topk, width)
    values, idx = scores.topk(k, dim=-1, sorted=False)
    if premasked:
        idx = idx.masked_fill(values == -torch.inf, width)
    idx = idx.sort(-1).values
    return idx.masked_fill(idx >= lengths, -1), candidates


def _filtered_selection(scores, selected):
    # live_topk includes -inf ties and returns the whole prefix when live <= k.
    # Stable compaction preserves chronological order without another sort.
    valid = (selected >= 0) & (scores.gather(-1, selected.clamp_min(0)) != -torch.inf)
    dest = valid.long().cumsum(-1) - 1
    k = selected.size(-1)
    out = selected.new_full((*selected.shape[:-1], k + 1), -1)
    out = out.scatter(-1, dest.masked_fill(~valid, k), selected.masked_fill(~valid, -1))
    return out[..., :k].contiguous()


def _paged_tiles(batch):
    # Delta offsets are relative to starts. Never split the private Q interval.
    for first in range(0, len(batch.starts), 128):
        sl = slice(first, first + 128)
        yield sl, (
            batch.table[sl].contiguous(), batch.starts[sl].contiguous(),
            batch.widths[sl].contiguous(), batch.positions[sl].contiguous(),
        )


def _paged_supported(x, batch):
    return (
        x.is_cuda and 1 <= batch.width <= 6 and batch.context <= 131072
        and batch.pages.page_size == 64
    )


def _join_tiles(parts):
    return parts[0] if len(parts) == 1 else torch.cat(parts, 0)


def _packed_rows(batch):
    offset = 0
    for row, (start, n) in enumerate(zip(batch.starts_list, batch.counts_list, strict=True)):
        yield row, slice(offset, offset + n), start + n
        offset += n


def _paged_prefix(pool, table, length):
    slots = pool.size(1)
    pages = table[:(length + slots - 1) // slots].long()
    return pool.index_select(0, pages).flatten(0, 1)[:length]


def _sm90_deepgemm_mqa_logits(device):
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] != 9:
        return None
    try:
        from deep_gemm import fp8_mqa_logits
    except (ImportError, OSError) as exc:
        logger.warning(
            "DeepGEMM fp8_mqa_logits unavailable on SM90 (%s); falling back to Triton varlen indexer.",
            exc,
        )
        return None
    return fp8_mqa_logits if callable(fp8_mqa_logits) else None


_INDEX_TILE = 2048


def _index_tile(logits, positions, ke, ratio, k_len, ids, blocks, candidates):
    from batchgen_kernels.triton.dsv41_csa2 import (
        _select_varlen,
        dsv41_live_topk_kernel,
    )

    scores = logits[:, :k_len]
    if blocks is not None:
        blocks = blocks.sort(dim=1).values
        blocks[:, 1:].masked_fill_(blocks[:, 1:] == blocks[:, :-1], -1)
        lanes = torch.arange(8, device=blocks.device)
        keys = (blocks.long().unsqueeze(-1) * 8 + lanes).flatten(1)
        valid = (keys >= 0) & (keys < ke[:, None])
        filtered = scores.gather(1, keys.clamp(0, k_len - 1)).masked_fill_(~valid, -torch.inf)
        k = min(ids.size(1), filtered.size(1))
        values, slots = filtered.topk(k, dim=1, sorted=False)
        if k < ids.size(1):
            ids.fill_(-1)
        ids[:, :k].copy_(keys.gather(1, slots))
        if k < ids.size(1):
            padded = values.new_full(ids.shape, -torch.inf)
            padded[:, :k].copy_(values)
            values = padded
    else:
        # One synthetic sequence. Q is an upper bound so tail tiles reuse the JIT.
        # WIDTH is unspecialized so any contiguous row stride avoids extra copies/JITs.
        if not logits.is_contiguous():
            logits = scores.contiguous()
        starts = positions.new_zeros(1)
        widths = positions.new_full((1,), k_len * ratio)
        dsv41_live_topk_kernel[(len(ids),)](
            logits, starts, widths, positions, ids, _INDEX_TILE, ratio,
            logits.size(1), ids.size(1), 512, True, num_warps=4,
        )
        values = scores.gather(1, ids.clamp_min(0).long())
    ids.masked_fill_((ids < 0) | (values == -torch.inf), k_len)
    ordered = ids.sort(dim=1).values
    ids.copy_(ordered.masked_fill_(ordered == k_len, -1))
    if candidates is not None:
        # clean_logits=False leaves the invisible suffix uninitialized.
        scores.masked_fill_(torch.arange(k_len, device=ke.device)[None] >= ke[:, None], -torch.inf)
        if k_len % 8:
            scores = F.pad(scores, (0, -k_len % 8), value=-torch.inf)
        pooled = scores.view(len(ids), -1, 8).amax(-1)
        last = ((ke.long() - 1) // 8).clamp_min(0)[:, None]
        value = pooled.gather(1, last)
        pooled.scatter_(1, last, value.masked_fill(value > -torch.inf, torch.inf))
        _select_varlen(pooled, candidates)


def _index_long_row(mqa, q, coeff, batch, pool, ratio, row, sl, k_len, filtered, source):
    from batchgen_kernels.triton.dsv41_microops import (
        dsv41_quantize_indexer_q_fp8,
        dsv41_unpack_indexer_68b_to_fp8,
    )

    cache = batch._packed_idx_fp8
    key = (batch.source, ratio, row)
    if key not in cache:
        cache[key] = dsv41_unpack_indexer_68b_to_fp8(pool, batch.table[row], k_len, ratio)
    q8, weights = dsv41_quantize_indexer_q_fp8(q[sl], coeff[sl])
    for start in range(0, len(q8), _INDEX_TILE):
        end = min(start + _INDEX_TILE, len(q8))
        tile = slice(sl.start + start, sl.start + end)
        positions = batch.positions[tile]
        ke = ((positions + 1) // ratio).clamp(0, k_len).int()
        logits = mqa(q8[start:end], cache[key], weights[start:end], torch.zeros_like(ke), ke,
                     clean_logits=False, max_seqlen_k=k_len)
        _index_tile(logits, positions, ke, ratio, k_len, batch.indices[tile],
                    batch.candidates[tile] if filtered else None,
                    batch.candidates[tile] if source else None)
        del logits


def _packed_index(q, coeff, batch, layer, ratio):
    c = batch.config
    pool = batch.pages.indexer[batch.source]
    if q.is_cuda:
        from batchgen_kernels.triton.dsv41_csa2 import (
            dsv41_varlen_fp4_indexer_topk,
        )

        source = layer == c.candidate_source_layer_id
        filtered = 0 <= c.candidate_source_layer_id < layer
        if filtered and batch.candidates is None:
            raise RuntimeError("missing CSA2 candidate source")

        def triton_rows(sel):
            return dsv41_varlen_fp4_indexer_topk(
                q[sel].contiguous(), coeff[sel].contiguous(), batch.row_of_tok[sel],
                batch.positions[sel], batch.table, pool, ratio, batch.context, topk=c.index_topk,
                candidate_blocks=batch.candidates[sel] if filtered else None,
                return_candidate_blocks=source,
            )

        mqa = _sm90_deepgemm_mqa_logits(q.device)
        cache = batch._packed_idx_fp8
        if cache and next(iter(cache))[0] != batch.source:
            cache.clear()
        long_rows, short = [], []
        if mqa is not None:
            for row, sl, end in _packed_rows(batch):
                if sl.stop - sl.start >= 256 and end // ratio >= 2048:
                    long_rows.append((row, sl, end // ratio))
                else:
                    short.append(sl)
        if long_rows:
            batch.indices = q.new_empty((len(q), c.index_topk), dtype=torch.int32)
            if source:
                batch.candidates = q.new_full((len(q), 2048), -1, dtype=torch.int32)
            if cache is None:
                batch._packed_idx_fp8 = {}
            with torch.cuda.device(q.device):
                for row, sl, k_len in long_rows:
                    _index_long_row(mqa, q, coeff, batch, pool, ratio, row, sl, k_len,
                                    filtered, source)
            if short:
                sel = torch.cat([torch.arange(s.start, s.stop, device=q.device) for s in short])
                result = triton_rows(sel)
                if source:
                    batch.indices[sel], batch.candidates[sel] = result
                else:
                    batch.indices[sel] = result
            return
        result = triton_rows(slice(None))
        if source:
            batch.indices, batch.candidates = result
        else:
            batch.indices = result
        return
    # CPU oracle preserves each row's score width, including top-k ties.
    selected, candidates = [], []
    for row, sl, end in _packed_rows(batch):
        raw = _paged_prefix(pool, batch.table[row], end // ratio)
        keys = unpack(raw, c.index_head_dim, "index")
        dots = torch.einsum("thd,kd->thk", q[sl], keys)
        scores = (dots.relu() * coeff[sl, :, None]).sum(1)
        lengths = (batch.positions[sl, None] + 1) // ratio
        prior = None if batch.candidates is None else batch.candidates[row]
        ids, keep = rank_keys(scores, lengths, c, layer, prior)
        selected.append(ids)
        candidates.append(keep)
    batch.indices = selected
    if layer == c.candidate_source_layer_id:
        batch.candidates = candidates


def _index(x, qr, batch, weights, layer, ratio):
    # Every successful path replaces the selection, even an empty prefix.
    batch._v4_ext_idx = None
    c = batch.config
    positions = _rope_positions(batch.positions)
    q = linear(qr, weights, "indexer.wq_b").unflatten(
        -1, (c.index_n_heads, c.index_head_dim)
    )
    if q.is_cuda and q.shape[-1] == 128 and q.dtype == torch.bfloat16:
        from batchgen_kernels.triton.dsv41_microops import (
            dsv41_rotary_round_fp4,
        )

        q = dsv41_rotary_round_fp4(q.contiguous(), positions, **_rope_params(c, True))
    else:
        q = rotary(q, positions, c, compressed=True)
        q = QuantizedKV.fp4(q, compressed=False).dequantize()
    coeff = F.linear(x, weights["indexer.weights_proj.weight"]) * (
        c.index_head_dim**-0.5 * c.index_n_heads**-0.5
    )
    if batch.positions.ndim == 1:
        return _packed_index(q[0], coeff[0], batch, layer, ratio)
    source = batch.source
    width = batch.context // ratio
    if not width:
        batch.indices = batch.positions.new_empty((*x.shape[:2], 0))
        return
    history = None if batch.prefill and batch.primary is None else (
        batch.pages.indexer[source].flatten(0, 1)
    )
    if (
        _paged_supported(x, batch) and ratio in (1, 2)
        and (c.index_n_heads, c.index_head_dim) == (32, 128)
        and c.candidate_block_size == 8
    ):
        from batchgen_kernels.triton.dsv41_csa2 import (
            dsv41_paged_fp4_indexer_candidate_scores_compact,
            dsv41_paged_fp4_indexer_scores,
        )

        num_blocks = (width + c.candidate_block_size - 1) // c.candidate_block_size
        topk_blocks = getattr(c, "candidate_topk_blocks", None)
        needs_filter = topk_blocks is None or num_blocks > topk_blocks
        filtered = needs_filter and 0 <= c.candidate_source_layer_id < layer
        if filtered and batch.candidates is None:
            raise RuntimeError("missing CSA2 candidate source")
        if history is not None:
            history = history.contiguous()
        results, candidates = [], []
        for sl, metadata in _paged_tiles(batch):
            previous = batch.candidates[sl].contiguous() if filtered else None
            args = (
                q[sl].bfloat16().contiguous(), coeff[sl].contiguous(), history,
                batch.keys[source][sl].contiguous(), *metadata, width, ratio,
            )
            # Larger source sets (up to 2048 blocks) retain the dense CUDA grid.
            if filtered and previous.size(-1) <= 128:
                scores, key_ids = dsv41_paged_fp4_indexer_candidate_scores_compact(
                    *args, candidate_blocks=previous
                )
            else:
                key_ids = None
                scores = dsv41_paged_fp4_indexer_scores(*args, candidate_blocks=previous)
            if key_ids is None and scores.is_cuda and 0 < c.index_topk <= 512:
                from batchgen_kernels.triton.dsv41_csa2 import dsv41_live_topk

                selected = dsv41_live_topk(
                    scores, *metadata[1:], ratio, min(c.index_topk, width), chronological=True
                )
                if filtered:
                    selected = _filtered_selection(scores, selected)
                if layer == c.candidate_source_layer_id and needs_filter:
                    lengths = (batch.positions[sl, :, None] + 1) // ratio
                    candidates.append(_candidate_blocks(scores, lengths, c))
            else:
                lengths = (batch.positions[sl, :, None] + 1) // ratio
                selected, keep = rank_keys(
                    scores, lengths, c, layer, previous, premasked=filtered, key_ids=key_ids,
                    width=width,
                )
                if layer == c.candidate_source_layer_id and needs_filter:
                    candidates.append(keep)
            results.append(selected)
        batch.indices = _join_tiles(results)
        if candidates:
            batch.candidates = _join_tiles(candidates)
        elif layer == c.candidate_source_layer_id:
            batch.candidates = None
        return
    # Fixed tile sizes bound score scratch. Neither the live length nor
    # the selected token count is materialized on the host.
    results, candidates = [], []
    queries = max(1, min(128, (1 << 22) // (len(x) * width)))
    for j in range(0, x.size(1), queries):
        sl = slice(j, j + queries)
        pieces = []
        for a in range(0, width, 4096):
            ids = torch.arange(a, min(a + 4096, width), device=x.device)
            pos = ((ids + 1) * ratio - 1).expand(len(x), -1)
            raw = batch.read(history, batch.keys[source], pos, ratio)
            raw = raw.masked_fill((pos >= (batch.starts + batch.widths)[:, None])[..., None], 0)
            keys = unpack(raw, c.index_head_dim, "index")
            dots = torch.einsum("bshd,btd->bsht", q[:, sl], keys)
            pieces.append((dots.relu() * coeff[:, sl, :, None]).sum(2))
        lengths = (batch.positions[:, sl, None] + 1) // ratio
        previous = None if batch.candidates is None else batch.candidates[:, sl]
        selected, keep = rank_keys(torch.cat(pieces, -1), lengths, c, layer, previous)
        results.append(selected)
        if layer == c.candidate_source_layer_id:
            candidates.append(keep)
    batch.indices = torch.cat(results, 1)
    if candidates:
        batch.candidates = torch.cat(candidates, 1)


def _v4_indices(batch, positions, valid, ratio):
    rows = _physical(batch.table, positions, 64, ratio)
    return rows.masked_fill(~valid, -1).int().contiguous(), valid.sum(-1, dtype=torch.int32).view(-1)


def _v4_win_indices(batch, positions, valid):
    if batch.slots is not None:
        ring_page = batch.slots[:, None, None] * 3 + (positions // 64) % 3
        rows = ring_page * 64 + (positions % 64)
        return rows.masked_fill(~valid, -1).int().contiguous(), valid.sum(-1, dtype=torch.int32).view(-1)
    return _v4_indices(batch, positions, valid, 1)


def _v4_window_meta(batch):
    """Window rows depend only on positions, so every layer shares one copy."""
    if batch._v4_win_idx is None:
        win = batch.config.sliding_window
        if batch.positions.is_cuda:
            from batchgen_kernels.triton.dsv41_microops import (
                dsv41_v4_window_indices,
            )

            batch._v4_win_idx = dsv41_v4_window_indices(
                batch.positions, batch.widths, win,
                table=None if batch.slots is not None else batch.table,
                slots=batch.slots,
            )
        else:
            end = batch.positions[..., None]
            pos = (end + 1 - win).clamp_min(0) + torch.arange(win, device=end.device)
            active = batch.widths[:, None, None] > 0
            batch._v4_win_idx = _v4_win_indices(batch, pos, active & (pos <= end))
    return batch._v4_win_idx


def _v4_extra_meta(batch, ratio):
    """Selected rows change only when an index source publishes new IDs."""
    ids = batch.indices
    key = (batch.source, ratio)
    cached = batch._v4_ext_idx
    if cached is not None and cached[0] == key and cached[1] is ids:
        return cached[2]
    if ids.is_cuda and ids.size(-1) <= 512:
        from batchgen_kernels.triton.dsv41_microops import (
            dsv41_v4_extra_indices,
        )

        meta = dsv41_v4_extra_indices(ids, batch.widths, batch.table, ratio)
    else:
        active = batch.widths[:, None, None] > 0
        meta = _v4_indices(batch, (ids + 1) * ratio - 1, active & (ids >= 0), ratio)
    batch._v4_ext_idx = key, ids, meta
    return meta


def _v4_sink(sink):
    """Cache a warmed FP32 sink for this weight's lifetime."""
    version = None if sink.is_inference() else sink._version
    key = (version, sink.device, sink.dtype, sink.numel())
    cached = getattr(sink, "_dsv41_v4_sink", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    padded = F.pad(sink.float(), (0, 64 - sink.numel()))
    # Capture records the pad without executing it. Do not publish that output.
    if not sink.is_cuda or not torch.cuda.is_current_stream_capturing():
        sink._dsv41_v4_sink = key, padded
    return padded


def _attend_v4(q, batch, layer, ratio, sink, *, q_padded=None):
    flash, metadata = batch.pages.v4_ops
    heads = sink.numel()
    indices, _ = _v4_window_meta(batch)
    extra = ext_indices = None
    k = 0
    if ratio and batch.indices is not None and batch.indices.size(-1):
        # Both rank_keys and chronological live_topk put padding last.
        k = batch.indices.size(-1)
        extra = batch.v4_compressed[batch.source]
        ext_indices, _ = _v4_extra_meta(batch, ratio)
    key = (len(q), extra is not None, k)
    cache = batch.v4_meta_cache
    if key not in cache:
        cache[key] = metadata()
    if q_padded is not None:
        q = q_padded
    elif q.size(2) != 64:
        q = F.pad(q, (0, 0, 0, 64 - q.size(2)))
    # FlashMLASchedMeta freezes split-KV scheduling on its first invocation and
    # does not re-read dynamic topk_length / extra_topk_length on subsequent
    # calls or CUDA-graph replays. Omit both so scheduling covers the fixed
    # index widths and FlashMLA masks -1 padding entries cleanly at every step.
    out, _ = flash(
        q, batch.v4_window[layer], None, None,
        head_dim_v=512, tile_scheduler_metadata=cache[key], num_splits=None,
        softmax_scale=512**-0.5, is_fp8_kvcache=True, use_legacy=True,
        attn_sink=_v4_sink(sink),
        indices=indices, topk_length=None, extra_k_cache=extra,
        extra_indices_in_kvcache=ext_indices, extra_topk_length=None,
    )
    return out[:, :, :heads, :]


def _compact_pages(table, count):
    # Include the sentinel even in full tables so the first sorted ID is
    # always invalid. Only unique needs to resolve a dynamic output size.
    flat = F.pad(table.flatten(), (0, 1), value=-1)
    flat.masked_fill_((flat < 0) | (flat >= count), -1)
    pages, inverse = torch.unique(flat, sorted=True, return_inverse=True)
    return pages[1:], inverse[:-1].view_as(table).int().sub_(1)


@dataclass
class _PackedV4:
    pages: torch.Tensor
    table: torch.Tensor
    window: torch.Tensor
    metadata: dict
    compressed: torch.Tensor | None = None
    source: tuple | None = None


def _prewarm_packed_index(device, config, mqa, kernels):
    q = torch.zeros((32, 32, 128), dtype=torch.bfloat16, device=device)
    for dtype in (torch.bfloat16, torch.float32):
        coeff = torch.zeros((32, 32), dtype=dtype, device=device)
        q8, weights = kernels.dsv41_quantize_indexer_q_fp8(q, coeff)
    ks = torch.zeros(32, dtype=torch.int32, device=device)
    ke = torch.full_like(ks, 256)
    table = ks.new_zeros(17)
    ids = ks.new_empty((1, config.index_topk))
    for ratio in (1, 2):
        pool = torch.zeros((16, 64 // ratio, 68), dtype=torch.uint8, device=device)
        for offset, length in enumerate((256, 511)):
            kv = kernels.dsv41_unpack_indexer_68b_to_fp8(pool, table[offset:], length, ratio)
            if length == 256:
                mqa(q8, kv, weights, ks, ke, clean_logits=False, max_seqlen_k=256)
        # Warm both aligned and unaligned slices of the packed positions vector.
        logits = weights.new_zeros((1, _INDEX_TILE))
        for offset in (0, 1):
            _index_tile(logits, ks[offset:offset + 1], ke[:1], ratio, _INDEX_TILE, ids, None, None)


def prewarm_packed_v4(device, config) -> None:
    """Precompile SM90 packed-prefill V4 conversion and index Triton kernels."""
    if device.type != "cuda":
        return
    mqa = _sm90_deepgemm_mqa_logits(device)
    flash = _sm90_flash_mla_ops(device)
    if mqa is None and flash is None:
        return
    from batchgen_kernels.triton import dsv41_microops as kernels

    if mqa is not None:
        with torch.cuda.device(device):
            _prewarm_packed_index(device, config, mqa, kernels)
    if flash is None:
        return

    page_ids_dtypes = (torch.int32, torch.int64)
    for count in (1, 2, 16):
        win_src = torch.zeros((count, 64, 528), dtype=torch.uint8, device=device)
        dst_win = torch.empty((1, 64, 1, 584), dtype=torch.uint8, device=device)
        for dtype in page_ids_dtypes:
            pids = torch.zeros(1, dtype=dtype, device=device)
            kernels.dsv41_convert_528_to_v4(win_src, pids, dst_win)
            for ratio in (1, 2):
                comp_src = torch.zeros((count, 64 // ratio, 288), dtype=torch.uint8, device=device)
                kernels.dsv41_convert_288_to_v4(comp_src, pids, dst_win)
    rows = torch.zeros(1, dtype=torch.int32, device=device)
    positions = torch.zeros(1, dtype=torch.int32, device=device)
    width = config.sliding_window
    topk = config.index_topk
    ids = torch.zeros((1, topk), dtype=torch.int32, device=device)
    for n_rows in (1, 2, 16):
        for n_cols in (1, 2, 16):
            tbl = torch.zeros((n_rows, n_cols), dtype=torch.int32, device=device)
            kernels.dsv41_varlen_v4_window_indices(rows, positions, tbl, width)
            for ratio in (1, 2):
                kernels.dsv41_varlen_v4_extra_indices(rows, positions, tbl, ids, ratio)


def _packed_attend_v4(q, batch, window, pool, ratio, sink, ops):
    from batchgen_kernels.triton import dsv41_microops as kernels

    flash, metadata = ops
    ids = batch.indices if ratio else None
    k = ids.size(-1) if ids is not None else 0
    width = batch.config.sliding_window
    if (q.ndim != 3 or q.size(-1) != 512 or q.dtype != torch.bfloat16
            or sink.shape != (64,) or not 1 <= width <= 128
            or (ids is not None and (ids.shape != (len(q), k) or k > 512))):
        raise ValueError("invalid packed V4 attention geometry")
    state = getattr(batch, "_packed_v4", None)
    if state is False:
        return None
    if state is None:
        # Skip oversized sparse tables before allocating the sort workspace.
        if batch.table.numel() > 4_000_000:
            batch._packed_v4 = False
            return None
        pages, table = _compact_pages(batch.table, len(window))
        # Bound both pools even for many one-token sequences with private pages.
        if not len(pages) or 2 * len(pages) * 64 * 584 + table.nbytes + pages.nbytes >= 512_000_000:
            batch._packed_v4 = False
            return None
        win = window.new_empty((len(pages), 64, 1, 584))
        state = batch._packed_v4 = _PackedV4(pages, table, win, {})
    kernels.dsv41_convert_528_to_v4(window, state.pages, state.window)
    if k:
        if pool.size(1) != 64 // ratio:
            raise ValueError("incompatible compressed page pool")
        key = (batch.source, ratio)
        # _publish_source advances monotonically. Only its latest pool is live.
        if state.source != key:
            # The side pool may only cover the live prefix of the K arena.
            if len(pool) < len(window):
                torch._assert_async(state.pages[-1] < len(pool), "missing compressed page")
            n = (len(state.pages) + ratio - 1) // ratio
            if state.compressed is None or len(state.compressed) != n:
                state.compressed = None
                state.compressed = window.new_empty((n, 64, 1, 584))
            kernels.dsv41_convert_288_to_v4(pool, state.pages, state.compressed)
            state.source = key

    # Tile FlashMLA queries to 2048 tokens so SM90 stays L2-resident and avoids
    # multi-GB split-KV temporary workspace growth on long packed chunks.
    tile = 2048
    result = torch.empty_like(q) if len(q) > tile else None
    for start in range(0, len(q), tile):
        sl = slice(start, start + tile)
        args = batch.row_of_tok[sl], batch.positions[sl], state.table
        win_idx = kernels.dsv41_varlen_v4_window_indices(*args, width)
        ext_idx = kernels.dsv41_varlen_v4_extra_indices(*args, ids[sl], ratio) if k else None
        key = (len(win_idx), bool(k), k)
        if key not in state.metadata:
            state.metadata[key] = metadata()
        out, lse = flash(
            q[sl].unsqueeze(0), state.window, None, None,
            head_dim_v=512, tile_scheduler_metadata=state.metadata[key], num_splits=None,
            softmax_scale=512**-0.5, is_fp8_kvcache=True, use_legacy=True,
            attn_sink=_v4_sink(sink), indices=win_idx.unsqueeze(0), topk_length=None,
            extra_k_cache=state.compressed if k else None,
            extra_indices_in_kvcache=ext_idx.unsqueeze(0) if k else None,
            extra_topk_length=None,
        )
        if result is None:
            return out[0]
        result[sl].copy_(out[0])
        del out, lse, win_idx, ext_idx
    return result


def _packed_attend(q, current, batch, layer, ratio, sink):
    c, p = batch.config, batch.pages.page_size
    window = batch.primary[layer].view(-1, p, current.size(-1))
    rows = batch.token_pages * p + batch.positions % p
    window.flatten(0, 1).index_copy_(0, rows, current)
    pool = batch.pages.compressed[batch.source] if ratio else None
    if q.is_cuda:
        if q.size(1) == 64 and c.head_dim == 512 and p == 64 and ratio in (0, 1, 2):
            ops = _sm90_flash_mla_ops(q.device)
            if ops is not None:
                out = _packed_attend_v4(q, batch, window, pool, ratio, sink, ops)
                if out is not None:
                    return out
        from batchgen_kernels.triton.dsv41_csa2 import dsv41_varlen_csa2_attend

        return dsv41_varlen_csa2_attend(
            q.contiguous(), batch.row_of_tok, batch.positions, batch.table, window,
            pool, batch.indices if ratio else None, sink.float().contiguous(),
            window=c.sliding_window, ratio=ratio or 1,
        )
    outputs = []
    for row, sl, end in _packed_rows(batch):
        table = batch.table[row]
        values = unpack(_paged_prefix(window, table, end), c.head_dim, "window")
        pos = batch.positions[sl, None]
        # Match the fixed window before compressed keys in the CUDA kernel.
        width = c.sliding_window if ratio else min(end, c.sliding_window)
        ids = (pos + 1 - c.sliding_window).clamp_min(0) + torch.arange(width)
        ids.masked_fill_(ids > pos, -1)
        if ratio:
            raw = _paged_prefix(pool, table, end // ratio)
            extras = unpack(raw, c.head_dim, "compressed")
            selected = batch.indices[row]
            ids = torch.cat((ids, torch.where(selected < 0, -1, selected + end)), 1)
            values = torch.cat((values, extras), 0)
        outputs.append(sparse_attention(q[None, sl], values[None], sink, ids[None])[0])
    return torch.cat(outputs)


def _attend(q, current, batch, layer, ratio, sink, *, q_padded=None):
    if batch.width == 1 and getattr(batch, "v4_window", None) is not None:
        return _attend_v4(q, batch, layer, ratio, sink, q_padded=q_padded)
    c = batch.config
    old = None if batch.primary is None else batch.primary[layer]
    if (
        _paged_supported(q, batch) and ratio in (0, 1, 2)
        and q.size(2) in (8, 16, 32, 64) and c.head_dim == 512
        and 1 <= c.sliding_window <= 128
        and (not ratio or batch.indices is None or batch.indices.size(-1) <= 512)
    ):
        from batchgen_kernels.triton.dsv41_csa2 import dsv41_paged_csa2_attend

        previous = delta = indices = None
        if old is not None:
            old = old.contiguous()
        if ratio and batch.indices is not None and batch.indices.size(-1):
            indices = batch.indices
            delta = batch.compressed[batch.source]
            if old is not None:
                previous = batch.pages.compressed[batch.source].flatten(0, 1).contiguous()
        outputs = []
        for sl, metadata in _paged_tiles(batch):
            outputs.append(dsv41_paged_csa2_attend(
                q[sl].contiguous(), old, current[sl].contiguous(), previous,
                None if delta is None else delta[sl].contiguous(),
                None if indices is None else indices[sl].contiguous(),
                *metadata, sink.contiguous(), ratio, sliding_window=c.sliding_window,
            ))
        return _join_tiles(outputs)
    win = c.sliding_window
    if batch.prefill and old is None and not ratio:
        win = min(win, batch.width)
    offsets = torch.arange(win, device=q.device)
    outputs = []
    for j in range(0, batch.width, 128):
        sl = slice(j, j + 128)
        end = batch.positions[:, sl, None]
        start = end + 1 - win
        if batch.prefill and old is None:
            start = start.clamp_min(0)
        pos = start + offsets
        valid = (pos >= 0) & (pos <= end)
        raw = batch.read(old, current, pos.clamp_min(0))
        values = unpack(raw.masked_fill(~valid[..., None], 0), c.head_dim, "window")
        if ratio and batch.indices.size(-1):
            ids = batch.indices[:, sl]
            source = batch.source
            previous = None if old is None else batch.pages.compressed[source].flatten(0, 1)
            raw = batch.read(
                previous, batch.compressed[source], ((ids + 1) * ratio - 1).clamp_min(0), ratio
            )
            extras = unpack(raw.masked_fill((ids < 0)[..., None], 0), c.head_dim, "compressed")
            values = torch.cat((values, extras), 2)
            valid = torch.cat((valid, ids >= 0), 2)
        # Each query owns a distinct gathered window + compressed selection.
        keys = values.flatten(0, 1)
        idx = torch.arange(keys.size(1), device=q.device).expand_as(valid)
        idx = idx.masked_fill(~valid, -1).flatten(0, 1)[:, None]
        query = q[:, sl].flatten(0, 1)[:, None]
        result = sparse_attention(query, keys, sink, idx)
        outputs.append(result[:, 0].unflatten(0, (len(q), -1)))
    return torch.cat(outputs, 1)


def _packed_wo_a(rounded, wo):
    groups, rank, _ = wo.shape
    tokens = rounded.size(1)
    result = rounded.new_empty((1, tokens, groups * rank))
    grouped = rounded.view(tokens, groups, -1)
    for start in range(0, tokens, 16384):
        chunk = grouped[start:start + 16384]
        projected = torch.bmm(chunk.transpose(0, 1), wo.transpose(1, 2)).transpose(0, 1)
        result[0, start:start + len(chunk)].view(len(chunk), groups, rank).copy_(projected)
        del projected
    return result


class ServingCSA2Attention(nn.Module):
    """Attention over rank-local heads with replicated KV. KV/index/candidate sources are distinct."""

    def __init__(self, config, layer, *, tp_size=1, comm=None):
        super().__init__()
        if tp_size < 1 or config.num_attention_heads % tp_size or config.o_groups % tp_size:
            raise ValueError("TP must divide both attention heads and output groups")
        self.tp_size, self.comm = tp_size, comm
        self.local_heads = config.num_attention_heads // tp_size
        self.local_o_groups = config.o_groups // tp_size
        self.config = config
        self.layer = layer
        self.ratio = config.compress_ratios[layer]

    def _row_group(self, x, batch, weights, *, borrow=False):
        c, i, ratio = self.config, self.layer, self.ratio
        positions = _rope_positions(batch.positions)
        qa, kv = _project_q_kv(x, weights)
        major = torch.cuda.get_device_capability(qa.device)[0] if qa.is_cuda else 0
        if major >= 9:
            from batchgen_kernels.triton.dsv41_mxfp8 import (
                dsv41_rms_norm_quant_fp8,
            )

            need_qr = i in c.index_source_layer_ids
            quantized = dsv41_rms_norm_quant_fp8(
                qa, weights["q_norm.weight"], c.rms_norm_eps,
                mn_fp32=_use_mn_fp32(qa, major), swizzle=major == 12, return_norm=need_qr,
            )
            if need_qr:
                qr, aq, a_scale = quantized
            else:
                aq, a_scale = quantized
            q = fp8_block32_gemm(aq, a_scale, weights["wq_b.weight"], weights["wq_b.scale"])
        else:
            qr = rms(qa, weights["q_norm.weight"], c.rms_norm_eps)
            q = linear(qr, weights, "wq_b")
        q = q.unflatten(-1, (self.local_heads, c.head_dim))
        v4_decode = batch.width == 1 and batch.v4_window is not None
        pad = 64 if v4_decode and self.local_heads < 64 else None
        q_out = (
            batch.v4_q_buf[:len(q)]
            if pad == 64 and batch.v4_q_buf is not None and len(q) <= len(batch.v4_q_buf)
            else None
        )
        if v4_decode and kv.is_cuda and q.is_cuda:
            from batchgen_kernels.triton.dsv41_microops import (
                dsv41_q_kv_rotary_v4_publish,
            )

            dst = None if batch.staged_window is None else batch.staged_window[i]
            q, current = dsv41_q_kv_rotary_v4_publish(
                q, kv, weights["kv_norm.weight"], c.rms_norm_eps, batch.positions,
                batch.v4_window[i], batch.starts, batch.widths, compressed=bool(ratio),
                pad_heads=pad, q_out=q_out, zero_pad=q_out is None,
                table=None if batch.slots is not None else batch.table, slots=batch.slots,
                window_out=dst, **_rope_params(c, bool(ratio)),
            )
        else:
            # Each CTA owns a whole (token, head) and loads each pair before writing.
            inplace = batch.varlen_prefill and pad is None and q.is_cuda
            q = rotary(
                q, positions, c, compressed=bool(ratio), pad_heads=pad,
                out=q if inplace else q_out, zero_pad=not inplace and q_out is None,
            )
            if v4_decode and kv.is_cuda:
                from batchgen_kernels.triton.dsv41_microops import (
                    dsv41_kv_rms_rotary_v4_publish,
                )

                dst = None if batch.staged_window is None else batch.staged_window[i]
                current = dsv41_kv_rms_rotary_v4_publish(
                    kv, weights["kv_norm.weight"], c.rms_norm_eps, batch.positions,
                    batch.v4_window[i], batch.starts, batch.widths, compressed=bool(ratio),
                    table=None if batch.slots is not None else batch.table, slots=batch.slots,
                    window_out=dst, **_rope_params(c, bool(ratio)),
                )
            else:
                kv = rms(kv, weights["kv_norm.weight"], c.rms_norm_eps)
                kv = rotary(kv, positions, c, compressed=bool(ratio))
                if v4_decode:
                    batch.store_v4(batch.v4_window[i], kv, batch.widths, "bf16")
                if kv.is_cuda:
                    from batchgen_kernels.triton.dsv41_microops import (
                        dsv41_quantize_window_pack,
                    )

                    dst = None if batch.staged_window is None else batch.staged_window[i]
                    current = dsv41_quantize_window_pack(kv, out=dst)
                else:
                    current = pack(QuantizedKV.window(kv))
        if i in c.kv_source_layer_ids:
            _publish_source(x, batch, weights, i, ratio)
        if i in c.index_source_layer_ids:
            _index(x, qr, batch, weights, i, ratio)
        if batch.varlen_prefill:
            out = _packed_attend(q[0], current[0], batch, i, ratio, weights["attn_sink"])[None]
            del q
        else:
            out = _attend(q, current, batch, i, ratio, weights["attn_sink"])
        if batch.offload is not None:
            batch.offload(i, current[0] if batch.varlen_prefill else current)
        else:
            batch.window[i] = current
        if out.is_cuda and out.size(-1) == 512:
            from batchgen_kernels.triton.dsv41_microops import (
                dsv41_rotary_inv_round_fp8,
            )

            rounded = dsv41_rotary_inv_round_fp8(
                out, positions, compressed=bool(ratio), **_rope_params(c, bool(ratio))
            )
            del out
        else:
            out = rotary(out, positions, c, compressed=bool(ratio), inverse=True)
            grouped = out.reshape(*x.shape[:2], self.local_o_groups, -1)
            if grouped.is_cuda:
                from batchgen_kernels.triton.dsv41_microops import (
                    dsv41_round_fp8_groups,
                )

                rounded = dsv41_round_fp8_groups(grouped)
            else:
                rounded = round_fp8_groups(grouped)
        wo = weights["wo_a.weight"].view(self.local_o_groups, c.o_lora_rank, -1)
        if self.local_o_groups == 1:
            out_flat = F.linear(rounded.view(*x.shape[:2], -1), wo[0])
        elif batch.varlen_prefill and rounded.size(1) > 16384:
            out_flat = _packed_wo_a(rounded, wo)
            del rounded
        elif x.is_cuda and x.size(0) * x.size(1) == 1:
            # Avoid einsum's extra transpose/copy launch on single-token decode.
            grouped = rounded.view(self.local_o_groups, 1, -1)
            out_flat = torch.bmm(grouped, wo.transpose(1, 2)).view(1, 1, -1)
        else:
            grouped = rounded.view(*x.shape[:2], self.local_o_groups, -1)
            out_flat = torch.einsum("bsgd,grd->bsgr", grouped, wo).flatten(2)
        dst = None
        if self.tp_size > 1 and borrow:
            ar_buf = tp_ar_buffer(self.comm, out_flat.size(0) * out_flat.size(1), out_flat.dtype)
            if ar_buf is not None:
                dst = ar_buf.view(*out_flat.shape[:-1], -1)
        if dst is None:
            out = linear(out_flat, weights, "wo_b")
        else:
            out = linear(out_flat, weights, "wo_b", out=dst)
        return all_reduce_tp(out, self.comm, borrow=borrow) if self.tp_size > 1 else out

    def forward(self, x, batches, *, weights):
        batch, = batches
        if len(x) != batch.positions.numel():
            raise ValueError("packed CSA2 token count disagrees with metadata")
        group = x[None] if batch.varlen_prefill else x.view(len(batch.starts), batch.width, -1)
        return self._row_group(group, batch, weights, borrow=True).flatten(0, 1)
