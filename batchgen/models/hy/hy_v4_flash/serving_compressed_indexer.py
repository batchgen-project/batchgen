"""Four-token group construction and causal expansion for coarse scoring."""
from functools import lru_cache
import math

import torch
import torch.nn.functional as F

from .compressed_indexer import transform
from .serving_arch import is_sm120 as _is_sm120


SCORE_QUERY_ROWS = 64
SM120_SCORE_QUERY_ROWS = 2048
_SM120_DECODE_CU_Q_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _sm120_decode_cu_q(device: torch.device, batch_size: int) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else (
        torch.cuda.current_device() if device.type == "cuda" else -1
    )
    key = (device.type, dev_idx, batch_size)
    cached = _SM120_DECODE_CU_Q_CACHE.get(key)
    if cached is None:
        cached = torch.arange(batch_size + 1, dtype=torch.int32, device=device)
        _SM120_DECODE_CU_Q_CACHE[key] = cached
    return cached


def select_rows(logits, positions):
    """Sort selected historical groups by position and append the live current group."""
    pos = positions.long()
    end = pos.clamp_min(0) // 4
    width = logits.size(1)
    ids = torch.arange(width, device=logits.device)
    scores = logits.masked_fill(ids >= end[:, None], -torch.inf)
    picked = scores.topk(min(511, width)).indices
    picked = torch.where(picked < end[:, None], picked, width).sort().values
    groups = F.pad(picked, (0, 512 - picked.size(1)), value=width)
    current = end.clamp_max(511)
    groups.scatter_(1, current[:, None], end[:, None])
    tokens = (4 * groups[:, :, None] + torch.arange(4, device=logits.device)).flatten(1)
    available = current * 4 + pos.remainder(4) + 1
    live = (torch.arange(2048, device=logits.device) < available[:, None]) & (pos[:, None] >= 0)
    return torch.where(live, tokens, -1).int()


def update_pool(indexer, hidden, positions, raw_ring, pool_keys, pool_scales, *,
                group_members, group_slots, ring_sources, ring_slots):
    """Batched fixed-size addressing assembled from the accepted chunk at admission.

    A nonnegative member indexes this chunk, a negative member is -(flat ring slot+1).
    group_slots are completed physical groups. ring_sources contain only the last
    writer to each ring slot. Read every group before overwriting the predecessor ring.
    """
    raw = indexer.token_key_norm(indexer.token_key_projection(hidden)).bfloat16()
    ring = raw_ring.view(-1, 131)
    xyz = positions.expand(3, -1).T
    if group_members.shape[0]:
        previous = ring[(-1-group_members).clamp_min(0)]
        current = group_members.clamp_min(0)
        members = torch.where((group_members >= 0)[:, :, None], raw[current], previous[:, :, :128])
        first = torch.where(group_members[:, :1] >= 0, xyz[current[:, 0]],
                            previous[:, 0, 128:].long()).T
        pooled = indexer.pool(members)
        keys, scales = transform(pooled[:, None], first, indexer.rope)
        where = ((group_slots // 64, group_slots % 64) if pool_keys.ndim == 3 else (group_slots,))
        pool_keys.view(torch.uint8)[where] = keys[:, 0].view(torch.uint8)
        pool_scales[where] = scales.flatten()
    ring.index_copy_(0, ring_slots, torch.cat((raw[ring_sources].float(), xyz[ring_sources].float()), -1))


@lru_cache(maxsize=SM120_SCORE_QUERY_ROWS)
def _sm120_prefill_cu_q(device, rows):
    """One sequence per query tile. Construct offsets directly on the device."""
    return torch.arange(0, rows + 1, rows, device=device, dtype=torch.int32)


def _pack_sm120_pool(keys, scales, width, device):
    """Each page stores all 64 FP8 keys followed by their 64 FP32 scales."""
    groups = keys.shape[0]
    num_pages = max(1, (width + 63) // 64)
    seq_pool = torch.zeros((num_pages, 64 * 132), dtype=torch.uint8, device=device)
    if groups > 0:
        padded_groups = num_pages * 64
        k_u8 = keys.contiguous().view(torch.uint8)
        s_f32 = scales.contiguous().float()
        if groups < padded_groups:
            k_pad = F.pad(k_u8, (0, 0, 0, padded_groups - groups))
            s_pad = F.pad(s_f32, (0, padded_groups - groups))
        else:
            k_pad = k_u8[:padded_groups]
            s_pad = s_f32[:padded_groups]
        seq_pool[:, : 64 * 128].copy_(k_pad.reshape(num_pages, 64 * 128))
        seq_pool[:, 64 * 128 :].view(torch.float32).copy_(s_pad.reshape(num_pages, 64))
    pool_cache = seq_pool.view(num_pages, 64, 132)
    pool_block_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    return pool_cache, pool_block_table, num_pages


def _score_sm120(indexer, hidden, latent, positions, keys, scales, ends, width, *, rope_positions, out=None):
    """Project one sequence once, tiling only coarse logits and selection."""
    from batchgen_kernels.triton.sm120_compressed_indexer import (
        sm120_compressed_indexer_coarse_logits,
    )

    pool_cache, pool_block_table, num_pages = _pack_sm120_pool(keys, scales, width, hidden.device)
    queries = indexer.query_projection(latent).view(len(latent), 16, 128)
    queries, qscale = transform(queries, rope_positions, indexer.rope)
    weights = (
        indexer.head_weight_projection(hidden).float()
        * qscale.squeeze(-1)
        / math.sqrt(16 * 128)
    ).contiguous()
    queries = queries.contiguous()
    row_num_groups = ends.to(torch.int32).clamp(min=0, max=len(keys)).contiguous()
    if out is None:
        out = torch.empty((len(hidden), 2048), dtype=torch.int32, device=hidden.device)
    for begin in range(0, len(hidden), SM120_SCORE_QUERY_ROWS):
        stop = min(begin + SM120_SCORE_QUERY_ROWS, len(hidden))
        rs = slice(begin, stop)
        logits = sm120_compressed_indexer_coarse_logits(
            queries[rs],
            weights[rs],
            _sm120_prefill_cu_q(hidden.device, stop - begin),
            row_num_groups[rs],
            pool_block_table,
            pool_cache,
            max_pools=num_pages * 64,
        )
        out[rs] = select_rows(logits[:, :width], positions[rs])
        del logits
    return out


def score(indexer, hidden, latent, positions, keys, scales, starts, ends, width, *, rope_positions=None):
    """Score contiguous packed group ranges. Starts/ends address gathered physical keys."""
    if rope_positions is None:
        rope_positions = positions
    if _is_sm120(hidden.device):
        return _score_sm120(indexer, hidden, latent, positions, keys, scales, ends, width,
                            rope_positions=rope_positions)
    import deep_gemm
    queries = indexer.query_projection(latent).view(len(latent), 16, 128)
    queries, qscale = transform(queries, rope_positions, indexer.rope)
    weights = indexer.head_weight_projection(hidden).float() * qscale.squeeze(-1) / math.sqrt(16 * 128)
    q32 = F.pad(queries.view(torch.uint8), (0, 0, 0, 16)).view(torch.float8_e4m3fn)
    logits = deep_gemm.fp8_mqa_logits(q32, (keys, scales), F.pad(weights, (0, 16)),
                                      starts, ends, max_seqlen_k=width, clean_logits=False)
    return select_rows(logits, positions)


def chunk_addresses(start, count, slot, physical_groups, device):
    """Build write/gather metadata off the hot path for one admitted prefill chunk."""
    if start < 0 or count <= 0 or slot < 0:
        raise ValueError("Invalid compressed-index chunk range or sequence slot")
    groups = range(start // 4, (start + count) // 4)
    if len(physical_groups) != len(groups):
        raise ValueError("Need one physical slot per completed group")
    ring_base = 4 * slot
    members = [[t-start if t >= start else -(1+ring_base+t%4) for t in range(g*4, g*4+4)]
               for g in groups]
    keep = torch.arange(max(0, count-4), count, dtype=torch.long, device=device)
    return dict(group_members=torch.tensor(members, dtype=torch.long, device=device).reshape(-1, 4),
                group_slots=torch.as_tensor(physical_groups, dtype=torch.long, device=device),
                ring_sources=keep, ring_slots=ring_base + (start + keep) % 4)


class IndexTailState:
    """Host-authoritative tail for target-only decoding, four rows per DSA layer and slot."""

    def __init__(self, layers, slots, device):
        self.host = torch.zeros((layers, slots, 4, 131), dtype=torch.float32,
                                pin_memory=torch.device(device).type == "cuda")
        self.device = self.host.to(device, copy=True)
        self._pending = None

    def publish(self):
        """Enqueue host writeback on the producing stream after a completed wave."""
        self.host.copy_(self.device, non_blocking=True)
        if self.device.is_cuda:
            self._pending = torch.cuda.current_stream(self.device.device).record_event()

    def checkpoint(self, slot):
        """Read host state at a phase/prefix boundary."""
        if self._pending is not None:
            self._pending.synchronize()
            self._pending = None
        return self.host[:, slot].clone()

    def restore(self, slot, saved):
        if saved.device.type != "cpu" or saved.dtype != self.host.dtype or saved.shape != self.host[:, slot].shape:
            raise ValueError("Invalid host compressed-index tail checkpoint")
        if self._pending is not None:
            self._pending.synchronize()
            self._pending = None
        self.host[:, slot].copy_(saved)
        self.device[:, slot].copy_(self.host[:, slot])


def prepare_decode_index(regime, positions, slots, page_table, sample_cache=None):
    """All DSA layers share logical rows or one coarse-scoring schedule for this step."""
    if regime == "dense":
        tokens = torch.arange(2048, dtype=torch.int32, device=positions.device)
        return torch.where(tokens <= positions[:, None], tokens, -1), None
    if regime != "sparse":
        raise ValueError(f"Unknown Flash decode regime {regime!r}")
    if _is_sm120(positions.device):
        cu_q = _sm120_decode_cu_q(positions.device, len(positions))
        table = page_table[slots.clamp_min(0).long()].to(torch.int32).contiguous()
        row_num_groups = torch.where(
            slots >= 0,
            (positions.clamp_min(0) // 4).to(torch.int32),
            0,
        ).contiguous()
        max_pools = table.size(1) * 64
        return None, ("sm120", cu_q, row_num_groups, table, max_pools)
    from batchgen_kernels.attention.dsa.paged_mqa_logits import plan_paged_mqa_logits
    from batchgen_kernels.attention.dsa.paged_mqa_scorer import paged_mqa_step_prologue_out
    lengths = (positions.clamp_min(0) // 4).int()
    table = page_table.new_empty((len(positions), page_table.size(1)))
    contexts = torch.empty_like(lengths[:, None])
    guarded = torch.empty_like(contexts)
    meta = paged_mqa_step_prologue_out(
        aux_page_table=page_table, aux_slot_indices=slots, cache_seqlens=lengths,
        block_table=table, context_lens=contexts, deep_gemm_context_lens=guarded, page_size=64)
    plan = None
    if sample_cache is not None:
        width = table.size(1) * 64
        b = len(positions)
        dummy_q = torch.empty((b, 32, 128), dtype=torch.float8_e4m3fn, device=positions.device)
        dummy_w = torch.empty((b, 32), dtype=torch.float32, device=positions.device)
        plan = plan_paged_mqa_logits(q=dummy_q, aux_blocked_k=sample_cache, head_gates=dummy_w,
                                     cache_seqlens=lengths, max_pages_per_seq=table.size(1),
                                     topk=min(511, width), max_seqlen=width, index_head_dim=128, page_size=64)
    return None, (lengths, table, guarded, meta, plan)


class CompressedPool:
    """One DSA layer's physical group pages and host-authoritative tail mirror."""

    def __init__(self, pages, slots, device):
        self.data = torch.empty((pages, 64 * 132), device=device, dtype=torch.uint8)
        self.keys = self.data[:, :64*128].view(pages, 64, 128).view(torch.float8_e4m3fn)
        self.scales = self.data[:, 64*128:].view(torch.float32)
        self.tail = IndexTailState(1, slots, device)
        pinned = torch.device(device).type == "cuda"
        self.host = torch.empty(self.data.shape, dtype=torch.uint8, pin_memory=pinned)

    def publish_pages(self, pages):
        """Flush complete pages before handing their host ownership to a prefix or new phase."""
        for page in pages:
            self.host[page].copy_(self.data[page], non_blocking=True)
        self.tail.publish()

    def restore_pages(self, pages, slot, tail):
        self.tail.restore(slot, tail)
        for page in pages:
            self.data[page].copy_(self.host[page], non_blocking=True)

    def bind(self, positions, write_addresses, read_slots, starts, ends, width, sequences, *, rope_positions):
        """Bind the phase's packed physical addresses to this layer's distinct storage."""
        def rows(indexer, hidden, latent):
            update_pool(indexer, hidden, rope_positions, self.tail.device, self.keys, self.scales,
                        **write_addresses)
            if width <= 511:
                # All history fits the budget. Selection is independent of logits.
                groups = (positions[:, None] + 1).clamp_min(0)
                tokens = torch.arange(2048, device=hidden.device)
                return torch.where(tokens < groups, tokens, -1).int()
            # Restrict the dense coarse-logit workspace to one query tile
            # and one sequence's prefix even when a packed wave has long hits.
            selected = torch.empty((len(hidden), 2048), dtype=torch.int32, device=hidden.device)
            sm120 = _is_sm120(hidden.device)
            for begin, stop, first, groups in sequences:
                gather = read_slots[first:first+groups]
                address = (gather // 64, gather % 64)
                keys = self.keys.view(torch.uint8)[address].view(torch.float8_e4m3fn)
                scales = self.scales[address]
                logical_width = ((groups + 63) // 64) * 64
                if sm120 and logical_width > 511:
                    seq = slice(begin, stop)
                    _score_sm120(indexer, hidden[seq], latent[seq], positions[seq], keys, scales,
                                 ends[seq] - first, logical_width, rope_positions=rope_positions[..., seq],
                                 out=selected[seq])
                    continue
                for row in range(begin, stop, SCORE_QUERY_ROWS):
                    rs = slice(row, min(row + SCORE_QUERY_ROWS, stop))
                    if logical_width <= 511:
                        tokens = torch.arange(2048, device=hidden.device)
                        selected[rs] = torch.where(tokens <= positions[rs, None], tokens, -1)
                    else:
                        selected[rs] = score(indexer, hidden[rs], latent[rs], positions[rs],
                                             keys, scales, starts[rs]-first, ends[rs]-first,
                                             logical_width, rope_positions=rope_positions[..., rs])
            return selected
        return rows

    def bind_decode(self, positions, slots, page_table, state_slots, dense_rows, scorer, *, rope_positions=None):
        """Use the same fixed launches for all four group residues in a decode bucket."""
        from batchgen_kernels.triton.hy4_flash import index_decode_write_kernel

        if rope_positions is None:
            rope_positions = positions
        # The page writer writes physical p into all three tail lanes. Correct
        # those lanes on device before the next step or host checkpoint. Padded
        # rows may alias a live slot, so they must contribute exactly zero.
        live = (slots >= 0) & (positions >= 0)
        ring_rows = state_slots.clamp_min(0).long() * 4 + positions.remainder(4)
        shifts = torch.where(live, rope_positions - positions, 0).expand(3, -1).T.float()

        def rows(indexer, hidden, latent):
            raw = indexer.token_key_norm(indexer.token_key_projection(hidden)).bfloat16()
            prior = self.tail.device[0, state_slots.clamp_min(0).long(), :3]
            members = torch.cat((prior[:, :, :128], raw[:, None].float()), 1)
            pooled = indexer.pool(members)
            keys, scales = transform(pooled[:, None], prior[:, 0, 128:].T, indexer.rope)
            index_decode_write_kernel[(len(hidden),)](
                self.data, self.tail.device, raw.contiguous(), keys.view(torch.uint8), scales,
                positions, slots, state_slots, page_table, page_table.stride(0))
            self.tail.device.view(-1, 131)[:, 128:].index_add_(0, ring_rows, shifts)
            return self._select(indexer, hidden, latent, positions, dense_rows, scorer,
                                rope_positions=rope_positions)
        return rows

    def bind_verify(self, positions, prev_lens, state_slots, dense_rows, scorer, save_view):
        from .serving_dfly import CompressedIndexerVerifyTransaction

        def rows(indexer, hidden, latent):
            raw = indexer.token_key_norm(indexer.token_key_projection(hidden)).bfloat16()
            view = CompressedIndexerVerifyTransaction.prepare_verify_view(
                self.tail, raw.view(-1, 6, 128), prev_lens, slot_indices=state_slots,
                pool_fn=indexer.pool, transform_fn=lambda x, pos: transform(x, pos, indexer.rope))
            save_view(view)
            return self._select(indexer, hidden, latent, positions, dense_rows, scorer, view)
        return rows

    def _select(self, indexer, hidden, latent, positions, dense_rows, scorer, view=None, *, rope_positions=None):
        if dense_rows is not None:
            return dense_rows
        q = indexer.query_projection(latent).view(-1, 16, 128)
        q8, qs = transform(q, positions if rope_positions is None else rope_positions, indexer.rope)
        w = (indexer.head_weight_projection(hidden).float() * qs.squeeze(-1) / math.sqrt(16*128)).contiguous()

        def finish(logits):
            if view is not None:
                overlay_candidates(logits, q8, w, view)
            return select_rows(logits, positions)

        if isinstance(scorer, tuple) and len(scorer) == 5 and scorer[0] == "sm120":
            from batchgen_kernels.triton.sm120_compressed_indexer import (
                sm120_compressed_indexer_coarse_logits,
            )
            _, cu_q, row_num_groups, table, max_pools = scorer
            logits = sm120_compressed_indexer_coarse_logits(
                q8.contiguous(),
                w,
                cu_q,
                row_num_groups,
                table,
                self.data.view(-1, 64, 132),
                max_pools=max_pools,
            )
            return finish(logits)
        from batchgen_kernels.attention.dsa.paged_mqa_logits import plan_paged_mqa_logits
        from batchgen_kernels.attention.dsa.paged_mqa_scorer import deep_gemm_paged_mqa_logits
        lengths, table, guarded, meta, plan = scorer
        width = table.size(1) * 64
        padded = F.pad(q8.view(torch.uint8), (0, 0, 0, 16)).view(torch.float8_e4m3fn)
        padded_w = F.pad(w, (0, 16)).contiguous()
        cache = self.data.view(-1, 64, 1, 132)
        if plan is None:
            plan = plan_paged_mqa_logits(q=padded, aux_blocked_k=cache, head_gates=padded_w,
                                         cache_seqlens=lengths, max_pages_per_seq=table.size(1),
                                         topk=min(511, width), max_seqlen=width, index_head_dim=128, page_size=64)
        logits = deep_gemm_paged_mqa_logits(padded[:, None], cache, padded_w, guarded, table, plan, meta)
        return finish(logits)


def overlay_candidates(logits, queries, weights, view):
    """Overlay the two private group scores before the usual causal top-k.

    The paged scorer only sees committed groups. A candidate beyond the
    last allocated column is invisible, including for a padded query.
    """
    batch = len(view.slots)
    dots = torch.bmm(queries.float().reshape(batch, 6 * 16, 128),
                     view.keys[0].float().transpose(1, 2))
    scores = (dots.relu().view(-1, 16, 2) * weights[..., None]).sum(1)
    scores = scores.view(batch, 6, 2) * view.scales[0, :, None]
    for i in range(2):
        group = view.first_groups[:, None] + i
        col = group.clamp_max(logits.size(1) - 1).expand(-1, 6).reshape(-1, 1)
        visible = ((group < view.historical_counts) & (group < logits.size(1))).reshape(-1, 1)
        values = torch.where(visible, scores[:, :, i].reshape(-1, 1), logits.gather(1, col))
        logits.scatter_(1, col, values)


class PackedIndexPlan:
    """Address complete and partial groups using the host admission batch's per-sequence pages."""

    def __init__(self, slots, starts, counts, page_tables, device, read_group_sources=None):
        members, completed, ring_src, ring_dst = [], [], [], []
        read_slots, lower, upper = [], [], []
        positions, row_slots, predecessor_rows, predecessor_history, external = [], [], [], [], []
        if len(slots) != len(set(slots)):
            raise ValueError("A sequence slot occurs twice in a packed chunk")
        if read_group_sources is not None and len(read_group_sources) != len(page_tables):
            raise ValueError("read_group_sources length must match packed sequence count")
        max_groups = 0
        self.sequences = []
        for row_idx, (slot, start, n, pages) in enumerate(zip(slots, starts, counts, page_tables, strict=True)):
            end = start + n
            if slot < 0 or start < 0 or n < 1 or len(pages)*64 < end//4 or any(p < 0 for p in pages):
                raise ValueError("Invalid slot, range or compressed group page table")
            first_row = len(positions)
            base = len(read_slots)
            self.sequences.append((first_row, first_row+n, base, end//4))
            def physical(g, tbl=pages):
                return tbl[g//64]*64 + g%64
            for g in range(start//4, end//4):
                members.append([first_row+t-start if t >= start else -(slot*4 + t%4 + 1)
                                for t in range(g*4, g*4+4)])
                completed.append(physical(g))
            for t in range(max(start, end-4), end):
                ring_src.append(first_row+t-start)
                ring_dst.append(slot*4 + t%4)
            sources = None if read_group_sources is None else read_group_sources[row_idx]
            if sources is None:
                read_slots.extend(physical(g) for g in range(end//4))
            else:
                covered = 0
                for g_start, g_end, owner_row in sources:
                    if g_start != covered or g_end < g_start or not 0 <= owner_row < len(page_tables):
                        raise ValueError("Invalid same-chunk prefix group source span")
                    owner_pages = page_tables[owner_row]
                    if len(owner_pages) * 64 < g_end:
                        raise ValueError("Same-chunk ancestor group table is shorter than span")
                    read_slots.extend(owner_pages[g // 64] * 64 + g % 64 for g in range(g_start, g_end))
                    covered = g_end
                if covered != end // 4:
                    raise ValueError(f"Same-chunk prefix group sources covered {covered}, expected {end // 4}")
            max_groups = max(max_groups, (end-1)//4)
            for t in range(start, end):
                row = first_row+t-start
                positions.append(t)
                row_slots.append(slot)
                lower.append(base)
                upper.append(base+t//4)
                predecessor_rows.append([max(0, row-i) for i in (1, 2)])
                predecessor_history.append([slot*2+max(0, min(1, 2+t-start-i)) for i in (1, 2)])
                external.append([t-i < start for i in (1, 2)])
        def indices(values):
            return torch.tensor(values, device=device, dtype=torch.long)
        self.positions = indices(positions).int()
        self.slots = indices(row_slots).int()
        self.write = dict(group_members=indices(members).reshape(-1, 4), group_slots=indices(completed),
                          ring_sources=indices(ring_src), ring_slots=indices(ring_dst))
        self.read_slots = indices(read_slots)
        self.starts, self.ends = indices(lower).int(), indices(upper).int()
        self.width = (max_groups + 63)//64*64
        self.prev = indices(predecessor_rows).reshape(-1, 2)
        self.old = indices(predecessor_history).reshape(-1, 2)
        self.external = torch.tensor(external, device=device, dtype=torch.bool).reshape(-1, 2)

    def predecessors(self, ids, history):
        return torch.where(self.external, history.device.flatten()[self.old], ids[self.prev])

    def bind(self, pool, *, rope_positions=None):
        return pool.bind(self.positions, self.write, self.read_slots, self.starts, self.ends, self.width, self.sequences,
                         rope_positions=self.positions if rope_positions is None else rope_positions)
