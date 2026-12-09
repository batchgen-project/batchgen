"""CPU parity and tensor-operation regressions for batched MLA drafting."""

from dataclasses import fields, replace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from batchgen.contracts.spec_algorithm import DraftParallelLayout
from batchgen.speculative.algorithms import common
from batchgen.speculative.algorithms.common import DraftMLAAttention
from batchgen.speculative.algorithms.draft_kv import MLADraftKVCacheStore, MLADraftKVSlice
from tests.speculative.test_dflash2 import cpu_only as cpu_only, tiny


def per_row_attention(module, hidden, positions, context):
    """Original per-row SDPA equations, including all dtype transitions."""
    batch, width, _ = hidden.shape
    query = module.q_b_proj(module.q_a_layernorm(module.q_a_proj(hidden))).reshape(
        batch, width, module.num_heads, module.nope_dim + module.rope_dim)
    q_nope, q_rope = query.split((module.nope_dim, module.rope_dim), -1)
    query = torch.cat((q_nope, module.rotary(q_rope, positions)), -1)
    latent, rope_key = module.project_kv(hidden, positions)
    outputs = []
    for row, cached in enumerate(context):
        combined = torch.cat((cached.latent, latent[row:row + 1]), 1)
        key_rope = torch.cat((cached.rope_key, rope_key[row:row + 1]), 1)
        projected = module.kv_b_proj(combined).reshape(
            1, -1, module.num_heads, module.nope_dim + module.v_dim)
        key_nope, value = projected.split((module.nope_dim, module.v_dim), -1)
        key = torch.cat((key_nope, key_rope.unsqueeze(2).expand(-1, -1, module.num_heads, -1)), -1)
        key_positions = torch.cat((cached.positions, positions[row:row + 1]), 1)
        valid = torch.cat((cached.mask, torch.ones_like(positions[row:row + 1], dtype=torch.bool)), 1)
        distance = positions[row:row + 1, :, None] - key_positions[:, None]
        mask = valid[:, None] & (distance >= 0) & (distance < module.window)
        attended = F.scaled_dot_product_attention(
            query[row:row + 1].float().transpose(1, 2), key.float().transpose(1, 2),
            value.float().transpose(1, 2), attn_mask=mask[:, None],
            dropout_p=0.0, scale=module.softmax_scale,
        ).transpose(1, 2).to(hidden.dtype)
        outputs.append(attended.flatten(-2))
    attended = torch.cat(outputs) if outputs else hidden.new_empty((0, width, module.num_heads * module.v_dim))
    output = module.o_proj(attended)
    return module.reduce(output) if module.layout.tp_size > 1 else output


def pack_mla_rows(rows, *, latent_dim=4, rope_dim=2, dtype=torch.float32):
    """Build the batched context contract from independent reference fixtures."""
    if not rows:
        return MLADraftKVSlice(torch.empty(0, 0, latent_dim, dtype=dtype),
                               torch.empty(0, 0, rope_dim, dtype=dtype),
                               torch.empty(0, 0, dtype=torch.int64),
                               torch.empty(0, 0, dtype=torch.bool),
                               torch.empty(0, dtype=torch.int64))
    width = max(row.latent.shape[1] for row in rows)
    def stack(name):
        values = []
        for row in rows:
            value = getattr(row, name)
            if value.ndim > 1:
                padding = (0, 0) * (value.ndim - 2) + (0, width - value.shape[1])
                value = F.pad(value, padding)
            values.append(value)
        return torch.cat(values)
    return MLADraftKVSlice(*(stack(f.name) for f in fields(MLADraftKVSlice)))


def attention_inputs(batch, dtype, cache_kind):
    width, capacity = 5, 13
    hidden = torch.randn(batch, width, 16, dtype=dtype)
    ends = torch.arange(batch) * 7 + 2
    positions = ends[:, None] + torch.arange(width)
    context = []
    for row in range(batch):
        cache_width = {'equal': capacity, 'empty': 0, 'ragged': row % (capacity + 1)}[cache_kind]
        # Ring-slot order includes expired, future and explicitly masked keys.
        slots = torch.arange(cache_width)
        key_positions = ends[row] - 1 - (ends[row] - 1 - slots).remainder(capacity)
        mask = (slots % 3 != 0) & (key_positions >= 0)
        if row % 4 == 1:
            key_positions[-1:] = ends[row] + 3
        if row % 4 == 0:
            mask[:] = False
        context.append(MLADraftKVSlice(
            torch.randn(1, cache_width, 4, dtype=dtype),
            torch.randn(1, cache_width, 4, dtype=dtype),
            key_positions[None], mask[None], ends[row:row + 1],
        ))
    return hidden, positions, pack_mla_rows(context, dtype=dtype)


class ScoreBudget(TorchDispatchMode):
    """Check actual softmax operands, independently of the tiling formula."""

    def __init__(self, budget):
        super().__init__()
        self.budget = budget
        self.shapes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten._softmax.default:
            scores = args[0]
            assert scores.dtype == torch.float32
            assert scores.numel() <= self.budget
            self.shapes.append(tuple(scores.shape))
        return func(*args, **(kwargs or {}))


def assert_parity(actual, expected):
    tolerance = 0.005 if actual.dtype == torch.bfloat16 else 1e-6
    torch.testing.assert_close(actual, expected, rtol=0.01 if actual.dtype == torch.bfloat16 else 0,
                               atol=tolerance)


@pytest.mark.parametrize('batch', [0, 1, 4, 32])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('cache_kind', ['equal', 'ragged', 'empty'])
@torch.no_grad()
def test_batched_attention_matches_per_row_without_expanding_kv(batch, dtype, cache_kind):
    torch.manual_seed(341)
    module = DraftMLAAttention(tiny(attention_window=8), layout=DraftParallelLayout(1, 0)).to(dtype)
    hidden, positions, context = attention_inputs(batch, dtype, cache_kind)
    expected = per_row_attention(module, hidden, positions, context)
    with patch.object(module.kv_b_proj, 'forward', side_effect=AssertionError('full KV projection')), \
         ScoreBudget(common._MLA_SCORE_ELEMENTS) as scores:
        actual = module(hidden, positions, context=context)
    assert_parity(actual, expected)
    assert actual.dtype == dtype
    assert actual.shape == hidden.shape
    assert len(scores.shapes) == bool(batch)


@pytest.mark.parametrize('batch', [4, 32, 64, 128])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_attention_tiles_cover_batch_and_bound_workspace(monkeypatch, batch, dtype):
    torch.manual_seed(953)
    module = DraftMLAAttention(tiny(attention_window=8), layout=DraftParallelLayout(1, 0)).to(dtype)
    hidden, positions, context = attention_inputs(batch, dtype, 'equal')
    expected = per_row_attention(module, hidden, positions, context)
    budget = 2 * module.num_heads * hidden.shape[1] * (13 + hidden.shape[1])
    monkeypatch.setattr(common, '_MLA_SCORE_ELEMENTS', budget)
    with patch.object(module.kv_b_proj, 'forward', side_effect=AssertionError('full KV projection')), \
         ScoreBudget(budget) as scores:
        actual = module(hidden, positions, context=context)
    assert_parity(actual, expected)
    assert sum(shape[0] for shape in scores.shapes) == batch
    assert len(scores.shapes) == batch // 2


@pytest.mark.parametrize('batch', [32, 64, 128])
@torch.no_grad()
def test_released_tp8_geometry_has_bounded_batched_calls(batch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    # Exercise released dimensions on CPU FakeTensors without GPU allocation.
    with FakeTensorMode():
        cfg = replace(tiny(), num_attention_heads=96, kv_lora_rank=512,
                      qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128)
        module = DraftMLAAttention(cfg, layout=DraftParallelLayout(8, 0), reduce=lambda x: x).bfloat16()
        hidden = torch.empty(batch, 5, 16, dtype=torch.bfloat16)
        positions = torch.empty(batch, 5, dtype=torch.int64)
        context = pack_mla_rows(tuple(MLADraftKVSlice(
            torch.empty(1, 1029, 512, dtype=torch.bfloat16),
            torch.empty(1, 1029, 64, dtype=torch.bfloat16),
            torch.empty(1, 1029, dtype=torch.int64),
            torch.empty(1, 1029, dtype=torch.bool),
            torch.empty(1, dtype=torch.int64),
        ) for _ in range(batch)))
        with patch.object(module.kv_b_proj, 'forward', side_effect=AssertionError('full KV projection')), \
             ScoreBudget(common._MLA_SCORE_ELEMENTS) as scores:
            actual = module(hidden, positions, context=context)
        assert actual.shape == hidden.shape
        assert sum(shape[0] for shape in scores.shapes) == batch
        assert len(scores.shapes) < batch


@torch.no_grad()
def test_large_ragged_batch_preserves_bf16_parity(monkeypatch):
    torch.manual_seed(953)
    module = DraftMLAAttention(tiny(attention_window=8), layout=DraftParallelLayout(1, 0)).bfloat16()
    hidden, positions, context = attention_inputs(128, torch.bfloat16, 'ragged')
    expected = per_row_attention(module, hidden, positions, context)
    monkeypatch.setattr(common, '_MLA_ATTENTION_WORKSPACE_BYTES', 48 * 1024)
    with ScoreBudget(common._MLA_SCORE_ELEMENTS) as scores:
        actual = module(hidden, positions, context=context)
    assert len(scores.shapes) > 1
    assert_parity(actual, expected)


@pytest.mark.parametrize('batch,width', [(0, 5), (4, 5), (4, 0)])
@torch.no_grad()
def test_attention_tp_reduces_once_including_empty_batch(batch, width):
    reductions = []

    def reduce(value):
        reductions.append(value.clone())
        return value * 2

    module = DraftMLAAttention(tiny(), layout=DraftParallelLayout(8, 0), reduce=reduce)
    hidden, positions, context = attention_inputs(batch, torch.float32, 'equal')
    hidden, positions = hidden[:, :width], positions[:, :width]
    expected = per_row_attention(module, hidden, positions, context)
    reductions.clear()
    actual = module(hidden, positions, context=context)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
    assert len(reductions) == 1
    assert reductions[0].shape == hidden.shape


def test_attention_rejects_oversized_key_row_before_expanding_kv(monkeypatch):
    module = DraftMLAAttention(tiny(), layout=DraftParallelLayout(1, 0))
    hidden, positions, context = attention_inputs(1, torch.float32, 'equal')
    monkeypatch.setattr(common, '_MLA_SCORE_ELEMENTS', 1)
    with patch.object(module.kv_b_proj, 'forward', side_effect=AssertionError('full KV projection')):
        with pytest.raises(ValueError, match='FP32 score budget'):
            module(hidden, positions, context=context)
    with pytest.raises(ValueError, match='exactly one slice per row'):
        module(hidden, positions, context=pack_mla_rows(()))


class FullRingReference(MLADraftKVCacheStore):
    """Pre-change full-ring update; inherited slicing/rollback inspect its state."""

    def append(self, seq_ids, layer_idx, latent, rope_key, *, counts=None, positions=None):
        width = latent.shape[1]
        if counts is None:
            counts = torch.full((len(seq_ids),), width, dtype=torch.int64)
        ends = self.lengths(seq_ids, layer_idx)
        for row, sid in enumerate(seq_ids):
            record = self._records[sid]
            end = ends[row] + counts[row]
            absolute = end - 1 - (end - 1 - self._positions).remainder(self.max_tokens)
            source = (absolute - ends[row]).clamp(0, width - 1)
            write = ((absolute >= ends[row]) & (absolute < end))[:, None]
            record.latent[layer_idx].copy_(torch.where(write, latent[row].index_select(0, source), record.latent[layer_idx]))
            record.rope_key[layer_idx].copy_(torch.where(write, rope_key[row].index_select(0, source), record.rope_key[layer_idx]))
            record.ends[layer_idx].copy_(end)
            record.floors[layer_idx].copy_(torch.maximum(record.floors[layer_idx], (end - self.max_tokens).clamp_min(0)))


def assert_cache_equal(actual, expected, ids):
    for sid in ids:
        for name in ('latent', 'rope_key', 'ends', 'floors'):
            torch.testing.assert_close(getattr(actual._records[sid], name),
                                       getattr(expected._records[sid], name), rtol=0, atol=0, equal_nan=True)
    for layer in range(actual._geometry[0]):
        torch.testing.assert_close(actual.lengths(ids, layer), expected.lengths(ids, layer), rtol=0, atol=0)
        for row, reference in zip(actual.slice_rows(ids, layer), expected.slice_rows(ids, layer)):
            for field in fields(row):
                torch.testing.assert_close(getattr(row, field.name), getattr(reference, field.name),
                                           rtol=0, atol=0, equal_nan=True)


class RingWrites(TorchDispatchMode):
    """Observe writes to cache storage, including views that alias its buffers."""

    def __init__(self, cache):
        super().__init__()
        self.buffers = {tensor.untyped_storage().data_ptr(): (sid, name)
                        for sid, record in cache._records.items()
                        for name in ('latent', 'rope_key')
                        for tensor in (getattr(record, name),)}
        self.writes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if args and isinstance(args[0], torch.Tensor):
            key = args[0].untyped_storage().data_ptr()
            mutable = func._schema.arguments[0].alias_info
            if key in self.buffers and mutable is not None and mutable.is_write:
                assert func == torch.ops.aten.index_copy_.default, f'whole-ring write: {func}'
                assert args[1] == 0
                self.writes.append((*self.buffers[key], args[2].clone()))
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('width', [1, 5, 11, 12, 13, 31])
@torch.no_grad()
def test_block_append_matches_full_ring_and_writes_only_block(dtype, width):
    torch.manual_seed(432)
    # Ring capacity 12; cover short counts within an oversized input as well
    # as valid prefixes that span multiple complete wraps.
    count_values = sorted({0, 1, width // 2, min(width, 11), min(width, 12), width})
    ids = tuple(range(len(count_values)))
    counts = torch.tensor(count_values)
    caches = [cls(8, rollback_tokens=4) for cls in (MLADraftKVCacheStore, FullRingReference)]
    for cache in caches:
        cache.allocate(ids, 2, 4, 2, dtype, 'cpu')
    actual, expected = caches
    for initial_width, initial_counts in [(9, torch.arange(len(ids)) + 3), (8, None)]:
        latent = torch.randn(len(ids), initial_width, 4, dtype=dtype)
        rope = torch.randn(len(ids), initial_width, 2, dtype=dtype)
        for layer in range(2):
            for cache in caches:
                cache.append(ids, layer, latent, rope, counts=initial_counts)
    assert_cache_equal(actual, expected, ids)
    for layer in (1, 0):
        ends = actual.lengths(ids, layer).clone()
        old = {sid: (r.latent.clone(), r.rope_key.clone()) for sid, r in actual._records.items()}
        latent = torch.randn(len(ids), width, 4, dtype=dtype)
        rope = torch.randn(len(ids), width, 2, dtype=dtype)
        valid = torch.arange(width)[None] < counts[:, None]
        # Invalid input must never contaminate the retained ring.
        latent.masked_fill_(~valid[..., None], float('nan'))
        rope.masked_fill_(~valid[..., None], float('inf'))
        positions = ends[:, None] + torch.arange(width)
        positions.masked_fill_(~valid, -999)
        recorder = RingWrites(actual)
        with recorder:
            actual.append(ids, layer, latent, rope, counts=counts, positions=positions)
        expected.append(ids, layer, latent, rope, counts=counts)
        assert_cache_equal(actual, expected, tuple(reversed(ids)))
        assert len(recorder.writes) == 2
        for (_, name, slots), expected_name in zip(recorder.writes, ('latent', 'rope_key')):
            assert name == expected_name
            candidates = torch.cat([
                actual._slots[sid] * actual.max_tokens
                + (ends[row] + max(0, count - actual.max_tokens)
                   + torch.arange(min(width, actual.max_tokens))) % actual.max_tokens
                for row, (sid, count) in enumerate(zip(ids, count_values))])
            assert torch.equal(slots, candidates)
            assert slots.unique().numel() == len(ids) * min(width, actual.max_tokens)
        for sid, count in zip(ids, count_values):
            for name in ('latent', 'rope_key'):
                # Masked lanes preserve old values; destinations outside the
                # supplied block are excluded from the batched write.
                touched = (ends[sid] + torch.arange(count)) % actual.max_tokens
                untouched = torch.ones(actual.max_tokens, dtype=torch.bool)
                untouched[touched] = False
                before = old[sid][0 if name == 'latent' else 1]
                torch.testing.assert_close(getattr(actual._records[sid], name)[layer, untouched],
                                           before[layer, untouched], rtol=0, atol=0)
    # Restore different accepted prefixes, inspect all ring slots, then reuse
    # the rolled-back cursors with a wrapped append.
    accepted = actual.lengths(ids) - counts.clamp_max(actual.rollback_tokens)
    for cache in caches:
        cache.rollback(ids, accepted)
    assert_cache_equal(actual, expected, ids)
    for layer in range(2):
        latent = torch.randn(len(ids), 5, 4, dtype=dtype)
        rope = torch.randn(len(ids), 5, 2, dtype=dtype)
        for cache in caches:
            cache.append(ids, layer, latent, rope)
    assert_cache_equal(actual, expected, ids)
    before = [(r.latent.clone(), r.rope_key.clone(), r.ends.clone(), r.floors.clone())
              for r in actual._records.values()]
    for cache in caches:
        with pytest.raises(RuntimeError, match='retained complete window'):
            cache.rollback(ids, cache.lengths(ids) - cache.max_tokens)
    for record, saved in zip(actual._records.values(), before):
        for tensor, snapshot in zip((record.latent, record.rope_key, record.ends, record.floors), saved):
            torch.testing.assert_close(tensor, snapshot, rtol=0, atol=0)
    assert_cache_equal(actual, expected, ids)


def test_empty_append_and_invalid_counts_do_not_mutate_cache():
    cache = MLADraftKVCacheStore(8)
    cache.allocate((), 1, 4, 2, torch.float32, 'cpu')
    cache.append((), 0, torch.empty(0, 20, 4), torch.empty(0, 20, 2))
    assert len(cache.slice_rows(())) == 0
    cache.allocate((0,), 1, 4, 2, torch.float32, 'cpu')
    record = cache._records[0]
    for count in (-1, 6):
        with pytest.raises(RuntimeError, match='invalid MLA append counts'):
            cache.append((0,), 0, torch.ones(1, 5, 4), torch.ones(1, 5, 2), counts=torch.tensor([count]))
    assert not record.latent.any() and not record.rope_key.any()
    assert not record.ends.any() and not record.floors.any()


@torch.no_grad()
def test_default_append_counts_keep_last_valid_tokens_across_multiple_wraps():
    actual, expected = MLADraftKVCacheStore(8), FullRingReference(8)
    for cache in (actual, expected):
        cache.allocate((1,), 1, 4, 2, torch.float32, 'cpu')
    for width in (7, 31, 2):
        latent = torch.arange(width * 4, dtype=torch.float32).reshape(1, width, 4)
        rope = latent[..., :2].contiguous()
        for cache in (actual, expected):
            cache.append((1,), 0, latent, rope)
        assert_cache_equal(actual, expected, (1,))
