"""HY4-Flash verify snapshots and accepted-prefix publication.

The caller owns slot/page leases, supplies per-layer pooling and RoPE, and
orders verify, acceptance and publication on the same stream. Discarding a
view rolls back the entire block. IDs here are target inputs (anchor first).
"""

from collections.abc import Mapping
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class HyV4FlashDflySpec:
    anchor_layer: int = 41
    target_kv_layers: tuple = (25, 29, 33, 37, 41)
    target_index_layers: tuple = (25, 29, 33, 37, 41)
    dfly_num_hidden_layers: int = 5
    dfly_block_size: int = 6
    verify_width: int = 6
    max_draft_k: int = 5
    rms_norm_eps: float = 1e-5
    dsa_rope_theta: float = 1e7
    n_dsa_layers: int = 12
    dsa_layer_indices: tuple = (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)
    compress_ratio: int = 4
    index_head_dim: int = 128
    group_page_size: int = 64
    host_page_size: int = 64
    draft_quantized_suffixes: tuple = (
        "self_attn.linear_gate.weight", "self_attn.q_b_proj.weight", "self_attn.o_proj.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
    )

    @classmethod
    def from_config(cls, config):
        cls.validate_config(config)
        return cls()

    @classmethod
    def validate_config(cls, config):
        def check(name, actual, expected):
            if actual != expected:
                raise ValueError(f"Expected {name}={expected!r}, got {actual!r}")

        try:
            check("num_hidden_layers", config.num_hidden_layers, 42)
            check("rms_norm_eps", config.rms_norm_eps, cls.rms_norm_eps)
            dsa = "deepseek_sparse_attention"
            check("rope_theta", config.rope_parameters[dsa]["rope_theta"], cls.dsa_rope_theta)
            check("layer_types", tuple(config.layer_types), tuple(
                dsa if i in cls.dsa_layer_indices else "sliding_attention" for i in range(42)))
            check("index_head_dim", config.index_head_dim, cls.index_head_dim)
            check("use_compressed_indexer", getattr(config, "use_compressed_indexer", True), True)
            ci = config.compressed_indexer
            check("compress_ratio", ci["compress_ratio"], cls.compress_ratio)
            for name, value in dict(head_dim=128, key_pooling="gated", num_attention_heads=16,
                                    group_topk=512, candidate_topk=2048, skip_fine_select=True,
                                    reuse_fine_indexer=False).items():
                if name in ci:
                    check(name, ci[name], value)
            draft = config.dfly_config
            for name in ("dfly_block_size", "dfly_num_hidden_layers"):
                check(name, draft[name], getattr(cls, name))
            kv = tuple(draft["dfly_target_kv_layers"])
            check("dfly_target_kv_layers", kv, cls.target_kv_layers)
            check("dfly_target_index_layer", tuple(draft["dfly_target_index_layer"]), cls.target_index_layers)
            # The released config implies the tap via its last target.
            for name in ("anchor_layer", "dfly_anchor_layer"):
                check(name, draft.get(name, kv[-1]), cls.anchor_layer)
                check(name, getattr(config, name, kv[-1]), cls.anchor_layer)
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError(f"Malformed Flash configuration: {exc}") from exc


_INT = (torch.int32, torch.int64)
_FP8 = torch.float8_e4m3fn


def _check(x, shape, dtype, device, name):
    types = dtype if isinstance(dtype, tuple) else (dtype,)
    if (not isinstance(x, torch.Tensor) or x.shape != shape or x.dtype not in types
            or x.device != device):
        raise ValueError(f"Expected {name} {shape} {dtype} on {device}")


def _require(condition, message):
    torch._assert_async(condition.all(), message)


def _unique_live(destinations):
    ordered = destinations.flatten().sort().values
    _require((ordered[1:] < 0) | (ordered[1:] != ordered[:-1]), "Duplicate live destination")


def _slots(indices, batch, size, device):
    if not batch or not size:
        raise ValueError("Expected nonempty batch and slot storage")
    if indices is None:
        if size != batch:
            raise ValueError("Explicit slots required for a non-batch-sized state")
        return torch.arange(batch, device=device)
    _check(indices, (batch,), _INT, device, "slots")
    _require(indices < size, "Slot out of bounds")
    slots = indices.long()
    _unique_live(slots)
    return slots


def _counts(counts, slots, width=6):
    _check(counts, slots.shape, _INT, slots.device, "accepted_counts")
    _require((counts >= 0) & (counts <= width), "Invalid accepted count")
    return torch.where(slots >= 0, counts.long(), 0)


def _range(n, ref):
    return torch.arange(n, device=ref.device)


def _history(history, ids, slots):
    if ids.ndim != 2 or not 1 <= ids.size(1) <= 6 or history.ndim != 2:
        raise ValueError("Expected [slots,2] history and [batch,width] verify IDs")
    _check(history, (len(history), 2), torch.long, ids.device, "history")
    _check(ids, ids.shape, _INT, history.device, "verify_token_ids")
    rows = _slots(slots, len(ids), len(history), ids.device)
    prior = torch.where(rows[:, None] >= 0, history[rows.clamp_min(0)], 0)
    return rows, torch.cat((prior, ids.long()), 1)


class EngramVerifyTransaction:
    @staticmethod
    def build_block_predecessors(history_buf, verify_token_ids, *, slot_indices=None, newest_first=False):
        """Chronological [prev2, prev1], or [prev1, prev2] for packed_hash."""
        slots, chain = _history(history_buf, verify_token_ids, slot_indices)
        pairs = chain[:, :-1].unfold(1, 2, 1)
        pairs = torch.where(slots[:, None, None] >= 0, pairs, 0)
        return pairs.flip(-1) if newest_first else pairs

    @staticmethod
    def commit_accepted(history_buf, verify_token_ids, accepted_counts, *, slot_indices=None):
        slots, chain = _history(history_buf, verify_token_ids, slot_indices)
        counts = _counts(accepted_counts, slots, verify_token_ids.size(1))
        pairs = chain.gather(1, counts[:, None] + _range(2, slots))
        _write(history_buf, slots, counts > 0, pairs)


def required_group_pages(seq_lens, verify_width=6, compress_ratio=4, group_page_size=64):
    """Only completed groups occupy physical pages. The ring is separate."""
    if any(type(n) is not int or n < 1 for n in (compress_ratio, group_page_size)):
        raise ValueError("Invalid group geometry")
    if type(verify_width) is not int or verify_width < 0:
        raise ValueError("Invalid verify width")
    if isinstance(seq_lens, torch.Tensor):
        _check(seq_lens, seq_lens.shape, _INT, seq_lens.device, "seq_lens")
        _require(seq_lens >= 0, "Negative sequence length")
        seq_lens = seq_lens.long()
    elif type(seq_lens) is not int or seq_lens < 0:
        raise ValueError("Expected nonnegative sequence lengths")
    groups = (seq_lens + verify_width) // compress_ratio
    return (groups + group_page_size - 1) // group_page_size


def delta_group_pages(seq_lens, verify_width=6, compress_ratio=4, group_page_size=64):
    return (required_group_pages(seq_lens, verify_width, compress_ratio, group_page_size)
            - required_group_pages(seq_lens, 0, compress_ratio, group_page_size))


# Fixed-shape stores are important here: boolean indexing on CUDA materializes
# a variable-length index, and clamping inactive destinations races slot zero.
if torch.version.cuda is not None:
    import triton
    import triton.language as tl

    @triton.jit
    def _store_bytes(base, offsets, live, src, width: tl.constexpr, block: tl.constexpr):
        row = tl.program_id(0)
        if tl.load(live + row):
            col = tl.program_id(1) * block + tl.arange(0, block)
            dst = base.to(tl.pointer_type(tl.uint8)) + tl.load(offsets + row)
            data = tl.load(src + row * width + col, col < width, 0)
            tl.store(dst + col, data, col < width)


def _write(dst, rows, live, values, offset=0, arena=None):
    """Copy contiguous payloads at byte offsets within strided records."""
    # A singleton strided slice may be contiguous but lack a unit last
    # stride. Give each scalar its own byte axis before reinterpreting.
    src = values.contiguous().unsqueeze(-1).view(torch.uint8).reshape(rows.numel(), -1)
    width = src.size(1)
    stride = dst.stride(0) * dst.element_size()
    offsets = (rows * stride + offset).contiguous()
    if src.is_cuda:
        base = dst if arena is None else arena.address + dst.data_ptr() - arena.data.data_ptr()
        block = min(256, triton.next_power_of_2(width))
        _store_bytes[(len(src), triton.cdiv(width, block))](
            base, offsets, live.contiguous(), src, width, block)
    else:
        storage = dst.view(torch.uint8).as_strided(
            ((len(dst) - 1) * stride + dst[0].numel() * dst.element_size(),), (1,))
        storage[offsets[live][:, None] + _range(width, src)] = src[live]


@dataclass(frozen=True)
class IndexVerifyView:
    """Layer-major snapshots, including a singleton layer for single-layer calls.

    group_counts includes the current input. Scoring uses historical_counts
    instead: the current group is expanded separately by causal selection.
    """
    raw_keys: torch.Tensor
    prior_tail: torch.Tensor
    keys: torch.Tensor
    scales: torch.Tensor
    first_groups: torch.Tensor
    group_counts: torch.Tensor
    historical_counts: torch.Tensor
    prev_lens: torch.Tensor
    slots: torch.Tensor

    def ring_after(self, counts):
        """Last accepted writer to each ring lane, including stale lanes."""
        last = self.prev_lens + counts - 1
        pos = last[:, None] - (last[:, None] - _range(4, last)) % 4
        index = pos - self.prev_lens[:, None]
        raw = self.raw_keys[:, _range(len(last), last)[:, None], index.clamp_min(0)]
        xyz = pos[None, :, :, None].expand(len(raw), -1, -1, 3)
        updated = torch.cat((raw.float(), xyz.float()), -1)
        return torch.where(index[None, :, :, None] >= 0, updated, self.prior_tail)

    def completed(self, counts):
        groups = self.first_groups[:, None] + _range(2, counts)
        return groups, groups < ((self.prev_lens + counts) // 4)[:, None]


def _tail(state, layers, device):
    buf = state if isinstance(state, torch.Tensor) else state.device
    if buf.ndim != 4 or not buf.is_contiguous() or not buf.size(1):
        raise ValueError("Expected contiguous nonempty index tail")
    _check(buf, (layers, buf.size(1), 4, 131), torch.float32, device, "tail")
    return buf


def _layer_values(value, layers):
    if isinstance(value, Mapping):
        value = tuple(value[i] for i in HyV4FlashDflySpec.dsa_layer_indices)
    if not isinstance(value, (tuple, list)):
        value = (value,)
    if len(value) != layers:
        raise ValueError("Expected one entry per index layer")
    return value


def _compress(members, positions, pool_fn, transform_fn):
    """transform_fn is transform with the layer's rope bound."""
    if not callable(pool_fn) or not callable(transform_fn):
        raise ValueError("Explicit pool and transform functions required")
    n = positions.numel()
    pooled = pool_fn(members.reshape(n, 4, 128))
    _check(pooled, (n, 128), torch.bfloat16, positions.device, "pooled")
    keys, scales = transform_fn(pooled[:, None], positions.flatten())
    _check(keys, (n, 1, 128), _FP8, positions.device, "keys")
    _check(scales, (n, 1, 1), torch.float32, positions.device, "scales")
    return keys.reshape(-1, 2, 128), scales.reshape(-1, 2)


def _pages(table, rows, logical, live, capacity):
    _check(table, table.shape, _INT, rows.device, "page table")
    if table.ndim != 2 or not table.numel():
        raise ValueError("Expected nonempty page table")
    _require(~live | ((rows >= 0) & (rows < len(table)) & (logical < table.size(1))),
             "Missing logical page")
    pages = table[torch.where(live, rows, 0), torch.where(live, logical, 0)].long()
    _require(~live | ((pages >= 0) & (pages < capacity)), "Invalid physical page")
    return pages


class CompressedIndexerVerifyTransaction:
    required_group_pages = staticmethod(required_group_pages)
    delta_group_pages = staticmethod(delta_group_pages)

    @staticmethod
    def prepare_verify_view(tail_state, raw_keys, prev_lens, *, pool_fn, transform_fn, slot_indices=None):
        """Supply one callable pair per layer, in DSA order or keyed by layer ID."""
        if raw_keys.ndim == 3:
            raw_keys = raw_keys.unsqueeze(0)
        if raw_keys.ndim != 4 or len(raw_keys) not in (1, 12) or not raw_keys.size(1):
            raise ValueError("Expected one or twelve layers and a nonempty batch")
        layers, batch = raw_keys.shape[:2]
        device = raw_keys.device
        _check(raw_keys, (layers, batch, 6, 128), torch.bfloat16, device, "raw_keys")
        _check(prev_lens, (batch,), _INT, device, "prev_lens")
        tail = _tail(tail_state, layers, device)
        slots = _slots(slot_indices, batch, tail.size(1), device).clone()
        _require((slots < 0) | (prev_lens >= 0), "Invalid prefix length")
        start = torch.where(slots >= 0, prev_lens.long(), 0)
        prior = tail[:, slots.clamp_min(0)]
        raw = raw_keys.clone()
        first = start // 4
        # Two possible groups, padded lanes never become visible to scoring.
        lane = _range(8, start)
        index = lane - (start % 4)[:, None]
        candidates = raw[:, _range(batch, start)[:, None], index.clamp(0, 5)]
        members = torch.where(index[None, :, :, None] < 0,
                              prior[:, :, lane % 4, :128].bfloat16(), candidates)
        positions = 4 * (first[:, None] + _range(2, start))
        positions = torch.where(positions + 4 <= start[:, None] + 6, positions, 0)
        pairs = [_compress(x, positions, pool, transform) for x, pool, transform in zip(
            members, _layer_values(pool_fn, layers), _layer_values(transform_fn, layers), strict=True)]
        keys, scales = zip(*pairs)
        steps = start[:, None] + _range(6, start)
        return IndexVerifyView(raw, prior, torch.stack(keys), torch.stack(scales), first,
                               torch.where(slots[:, None] >= 0, (steps + 1) // 4, 0),
                               torch.where(slots[:, None] >= 0, steps // 4, 0), start, slots)

    @staticmethod
    def commit_accepted(view, accepted_counts, pools, group_page_table, *, tail_state=None,
                        page_rows=None):
        """Default table rows are state slots. Pass page_rows for packed decode.

        Omit tail_state to update each CompressedPool's own one-layer tail.
        """
        counts = _counts(accepted_counts, view.slots)
        layers = len(view.raw_keys)
        pools = _layer_values(pools, layers)
        device = counts.device
        if tail_state is None:
            tails = [_tail(pool.tail, 1, device)[0] for pool in pools]
        else:
            tails = _tail(tail_state, layers, device)
        rows = view.slots if page_rows is None else page_rows
        _check(rows, counts.shape, _INT, device, "page_rows")
        groups, live = view.completed(counts)
        pages = _pages(group_page_table, rows[:, None], groups // 64, live, len(pools[0].data))
        _unique_live(torch.where(live, pages * 64 + groups % 64, -1))
        for pool, tail in zip(pools, tails, strict=True):
            _check(pool.data, (len(pools[0].data), 64 * 132), torch.uint8, device, "pool.data")
            if not pool.data.is_contiguous() or not len(pool.data):
                raise ValueError("Expected nonempty contiguous pool pages")
            _require(view.slots < len(tail), "Invalid destination slot")
        rings = view.ring_after(counts)
        for pool, tail, ring, keys, scales in zip(pools, tails, rings, view.keys, view.scales, strict=True):
            _write(tail, view.slots, counts > 0, ring)
            _write(pool.data, pages.flatten(), live.flatten(), keys, (groups.flatten() % 64) * 128)
            _write(pool.data, pages.flatten(), live.flatten(), scales, 8192 + (groups.flatten() % 64) * 4)


class HostPagesVerifyCommitter:
    @staticmethod
    def plan_and_commit_accepted(host_arena, slot_ids, prev_lens, accepted_counts, *,
                                 host_page_table, history_buf, verify_token_ids, view):
        """Publish after acceptance using pre-commit history and the verify snapshot.

        Table rows are indexed by slot_ids. CUDA publication requires map_device
        and the caller's exclusive write lease on each touched host page.
        """
        arena = host_arena
        n = len(arena.lengths)
        cpu = torch.device("cpu")
        if arena.page_tokens != 64 or tuple(arena.layers) != HyV4FlashDflySpec.dsa_layer_indices:
            raise ValueError("Unexpected host page geometry")
        _check(arena.lengths, (n,), torch.long, cpu, "lengths")
        _check(arena.raw_ids, (n, 2), torch.long, cpu, "raw_ids")
        _check(arena.groups, (n, 12, 16, 132), torch.uint8, cpu, "groups")
        _check(arena.tails, (n, 12, 1, 4, 131), torch.float32, cpu, "tails")
        batch = len(view.slots)
        device = view.slots.device
        record_bytes = 24 + 12 * (16 * 132 + 4 * 131 * 4)
        if view.slots.is_cuda:
            _check(arena.data, (n, record_bytes), torch.uint8, cpu, "arena.data")
            for field, offset in ((arena.lengths, 0), (arena.raw_ids, 8), (arena.groups, 24),
                                  (arena.tails, 24 + 12 * 16 * 132)):
                if (field.data_ptr() != arena.data.data_ptr() + offset
                        or field.stride(0) * field.element_size() != record_bytes):
                    raise ValueError("Host fields must share the mapped record layout")
        if not n or len(view.raw_keys) != 12 or (view.slots.is_cuda and not hasattr(arena, "address")):
            raise ValueError("Expected full-layer view and accessible host arena")
        _check(slot_ids, (batch,), _INT, device, "slot_ids")
        _check(prev_lens, (batch,), _INT, device, "prev_lens")
        _check(verify_token_ids, (batch, 6), _INT, device, "verify_token_ids")
        slots, chain = _history(history_buf, verify_token_ids, slot_ids)
        _require((slots == view.slots) & ((slots < 0) | (prev_lens == view.prev_lens)),
                 "Host commit disagrees with verify snapshot")
        counts = _counts(accepted_counts, slots)
        start = view.prev_lens
        end = start + counts
        boundary = (start // 64 + 1) * 64
        stops = torch.stack((torch.minimum(end, boundary), end), 1)
        begins = torch.stack((start, boundary), 1)
        live = stops > begins
        pages = _pages(host_page_table, slots[:, None], begins // 64, live, n)
        _unique_live(torch.where(live, pages, -1))

        groups, complete = view.completed(counts)
        group_pages = pages.gather(1, (groups // 16 - start[:, None] // 64))
        packed = torch.cat((view.keys.view(torch.uint8),
                            view.scales.unsqueeze(-1).view(torch.uint8)), -1)
        layer = _range(12, slots)
        offsets = (layer * 16 + groups[:, :, None] % 16) * 132
        _write(arena.groups, group_pages[:, :, None].expand_as(offsets).flatten(),
               complete[:, :, None].expand_as(offsets).flatten(), packed.permute(1, 2, 0, 3),
               offsets.flatten(), arena)

        for j in range(2):
            stop = stops[:, j]
            # A group-closing token writes only a group. Preserve the last
            # partial snapshot even on closed pages, exactly as decode does.
            partial = stop - (stop % 4 == 0).long()
            ring = view.ring_after((partial - start).clamp_min(0))
            page = pages[:, j]
            _write(arena.tails, page, partial > begins[:, j], ring.transpose(0, 1), arena=arena)
            ids = chain.gather(1, (stop - start)[:, None] + _range(2, slots))
            _write(arena.raw_ids, page, live[:, j], ids, arena=arena)
            _write(arena.lengths[:, None], page, live[:, j], stop, arena=arena)
