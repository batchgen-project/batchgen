"""CPU math, storage and dispatch contracts for batched private draft KV."""

from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from batchgen.speculative.algorithms.common import Attention, DraftMLAAttention, attend
from batchgen.speculative.algorithms.draft_kv import DraftKVCacheStore, MLADraftKVCacheStore
from batchgen.speculative.algorithms.eagle3 import Eagle3DraftHead
from batchgen.speculative.serving_cache import ServingDraftKVCacheStore
from tests.speculative.test_decode_regressions import cpu_only as cpu_only
from tests.speculative.test_dflash2 import tiny
from tests.speculative.test_dflash2_batched import per_row_attention
from tests.speculative.test_hotpath_contracts import forbid_host_readback
from tests.speculative.test_stage5_algorithms import build, config_for, make_state, make_view, prime
from batchgen.contracts.spec_algorithm import DraftParallelLayout


def reference_attention(module, hidden, positions, context, causal):
    """Independent scalar-row FP32 equations, with explicit empty softmax."""
    batch, width = hidden.shape[:2]
    q = module.rotary(module.q_norm(module.q_proj(hidden).reshape(
        batch, width, module.num_heads, module.head_dim)), positions)
    k, v = module.project_kv(hidden, positions)
    outputs = []
    for row in range(batch):
        length = int(context.lengths[row])
        keys = torch.cat((context.k[row, :length], k[row]))
        values = torch.cat((context.v[row, :length], v[row]))
        keys = keys.repeat_interleave(module.num_heads // module.num_kv_heads, 1)
        values = values.repeat_interleave(module.num_heads // module.num_kv_heads, 1)
        distance = torch.arange(length, length + width)[:, None] - torch.arange(length + width)
        visible = torch.ones_like(distance, dtype=torch.bool)
        if causal:
            visible &= distance >= 0
        if module.sliding_window is not None:
            visible &= distance < module.sliding_window
        scores = torch.einsum('qhd,khd->hqk', q[row].float(), keys.float()) * module.head_dim ** -0.5
        scores.masked_fill_(~visible, -torch.inf)
        any_visible = visible.any(-1, keepdim=True)
        probs = torch.where(any_visible, torch.where(any_visible, scores, 0).softmax(-1), 0)
        outputs.append(torch.einsum('hqk,khd->qhd', probs, values.float()).to(hidden.dtype).flatten(-2))
    return module.o_proj(torch.stack(outputs))


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('causal', [False, True])
@pytest.mark.parametrize('window', [None, 1, 3])
@pytest.mark.parametrize('kv_heads', [1, 2, 4])
@torch.no_grad()
def test_batched_gqa_cache_attention_matches_math(dtype, causal, window, kv_heads, monkeypatch):
    torch.manual_seed(77)
    cfg = SimpleNamespace(hidden_size=16, num_attention_heads=4, num_key_value_heads=kv_heads,
                          head_dim=4, rms_norm_eps=1e-6, sliding_window=window)
    module = Attention(cfg).to(dtype)
    cache = DraftKVCacheStore(16)
    ids = (80, 7, 23)
    cache.reserve(3, 2, kv_heads, 4, dtype, 'cpu')
    cache.prepare_rows(dict(zip(ids, (1, 7, 11))), token_budget=19)
    cache.allocate(ids, 2, kv_heads, 4, dtype, 'cpu')
    key = torch.randn(3, 9, kv_heads, 4, dtype=dtype)
    value = torch.randn_like(key)
    for layer in range(2):
        cache.append(ids, layer, key, value, counts=torch.tensor([0, 5, 9]))
    cache.rollback(ids, torch.tensor([0, 2, 6]))
    # Stale non-finite data must not enter attention after rollback.
    for sid, length in zip(ids, (0, 2, 6)):
        cache._records[sid].k[:, length:].fill_(torch.nan)
        cache._records[sid].v[:, length:].fill_(torch.inf)
    context = cache.slice_rows(tuple(reversed(ids)), 1)
    hidden = torch.randn(3, 4, 16, dtype=dtype)
    positions = context.lengths[:, None] + torch.arange(4)
    expected = reference_attention(module, hidden, positions, context, causal)
    calls = []
    sdpa = F.scaled_dot_product_attention

    def record(q, k, v, **kwargs):
        calls.append((q.shape, k.shape, kwargs['enable_gqa']))
        return sdpa(q, k, v, **kwargs)

    with monkeypatch.context() as guard:
        forbid_host_readback(guard)
        guard.setattr(F, 'scaled_dot_product_attention', record)
        actual = module(hidden, positions, context=context, causal=causal)[0]
    assert calls == [(torch.Size([3, 4, 4, 4]), torch.Size([3, kv_heads, 15, 4]), kv_heads != 4)]
    torch.testing.assert_close(actual, expected, atol=1e-6 if dtype == torch.float32 else 0.004,
                               rtol=1e-5 if dtype == torch.float32 else 0.008)
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('key_width', [0, 7])
def test_all_masked_sdpa_is_finite_zero(dtype, key_width):
    q = torch.randn(3, 2, 4, 4, dtype=dtype)
    k = torch.randn(3, key_width, 2, 4, dtype=dtype)
    result = attend(q, k, k, torch.zeros(3, 2, key_width, dtype=torch.bool))
    assert torch.equal(result, torch.zeros_like(q))


class CacheOperations(TorchDispatchMode):
    def __init__(self, buffers, *, forbid_writes=False):
        super().__init__()
        self.buffers = {t.untyped_storage().data_ptr() for t in buffers}
        self.forbid_writes = forbid_writes
        self.operations = Counter()
        self.writes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.operations[str(func)] += 1
        if args and isinstance(args[0], torch.Tensor):
            alias = func._schema.arguments[0].alias_info
            if alias is not None and alias.is_write and args[0].untyped_storage().data_ptr() in self.buffers:
                assert not self.forbid_writes, f'rollback touched KV: {func}'
                self.writes.append((func, args[2].clone()))
        return func(*args, **(kwargs or {}))


def cache_fixture(kind, batch, capacity=32, layers=2, dtype=torch.float32):
    ids = tuple(range(batch))
    cls = DraftKVCacheStore if kind == 'gqa' else MLADraftKVCacheStore
    cache = cls(capacity)
    dims = (1, 4) if kind == 'gqa' else (4, 2)
    cache.allocate(ids, layers, *dims, dtype, 'cpu')
    shape = (batch, 3, 1, 4) if kind == 'gqa' else (batch, 3, 4)
    key = torch.randn(shape, dtype=dtype)
    value = -key if kind == 'gqa' else key[..., :2].clone()
    buffers = (cache._k, cache._v) if kind == 'gqa' else (cache._latent, cache._rope)
    return cache, ids, key, value, buffers


@pytest.mark.parametrize('kind', ['gqa', 'mla'])
def test_kernel_dispatch_counts_do_not_scale_with_rows_or_capacity(kind, monkeypatch):
    observed = []
    for batch, capacity in ((1, 32), (17, 32), (17, 4096)):
        cache, ids, key, value, buffers = cache_fixture(kind, batch, capacity)
        # Warm membership/shape-only indices; they never depend on lengths.
        cache.append(ids, 0, key, value)
        cache.append(ids, 1, key, value)
        counts = torch.ones(batch, dtype=torch.int64)
        with monkeypatch.context() as guard:
            forbid_host_readback(guard)
            with CacheOperations(buffers) as append:
                cache.append(ids, 0, key, value, counts=counts)
            with CacheOperations(buffers) as read:
                cache.slice_rows(ids)
                cache.lengths(ids)
            with CacheOperations(buffers, forbid_writes=True) as rollback:
                cache.rollback(ids, counts)
        assert len(append.writes) == 2
        for _, destinations in append.writes:
            assert destinations.unique().numel() == destinations.numel()
            assert destinations.numel() <= batch * key.shape[1]
        observed.append((append.operations, read.operations, rollback.operations))
    assert observed[0] == observed[1] == observed[2]


@pytest.mark.parametrize('kind', ['gqa', 'mla'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_persistent_slabs_cross_inference_mode_rollback_and_reuse(kind, dtype, monkeypatch):
    with torch.inference_mode():
        cache, ids, key, value, buffers = cache_fixture(kind, 3, dtype=dtype)
        for layer in range(2):
            cache.append(ids, layer, key, value)
        cache.slice_rows(ids)
    assert not any(torch.is_inference(t) for t in buffers)
    old = tuple(t.clone() for t in buffers)
    with torch.no_grad(), monkeypatch.context() as guard:
        forbid_host_readback(guard)
        with CacheOperations(buffers, forbid_writes=True):
            cache.rollback((2, 0, 1), torch.tensor([0, 2, 1]))
        for layer in range(2):
            cache.append((2, 0, 1), layer, key + 20, value + 30, counts=torch.tensor([3, 0, 2]))
    for layer in range(2):
        torch.testing.assert_close(cache.lengths((2, 0, 1), layer), torch.tensor([3, 2, 3]))
        context = cache.slice_rows((2, 0, 1), layer)
        result = context.k if kind == 'gqa' else context.latent
        torch.testing.assert_close(result[0, :3], key[0] + 20)
        torch.testing.assert_close(result[1, :2], key[0, :2])
        torch.testing.assert_close(result[2, 1:3], key[2, :2] + 20)
    assert any(not torch.equal(a, b) for a, b in zip(old, buffers))
    cache.evict((2,))
    if kind == 'gqa':
        cache.allocate((9,), 2, 1, 4, dtype, 'cpu')
    else:
        cache.allocate((9,), 2, 4, 2, dtype, 'cpu')
    assert cache.lengths((9,)).tolist() == [0]
    assert not cache.slice_rows((9,)).mask.any()


@pytest.mark.parametrize('cls', [DraftKVCacheStore, ServingDraftKVCacheStore])
def test_inference_mode_admission_growth_preserves_committed_prefix(cls):
    cache = cls(32)
    with torch.inference_mode():
        cache.reserve(3, 2, 1, 4, torch.bfloat16, 'cpu')
        cache.prepare_rows({7: 3, 1: 5}, token_budget=8)
        cache.allocate((7, 1), 2, 1, 4, torch.bfloat16, 'cpu')
        key = torch.randn(2, 3, 1, 4, dtype=torch.bfloat16)
        for layer in range(2):
            cache.append((7, 1), layer, key, -key, counts=torch.tensor([2, 3]))
        cache.prepare_rows({1: 11, 7: 3, 9: 2}, token_budget=16)
        cache.allocate((9,), 2, 1, 4, torch.bfloat16, 'cpu')
    with torch.no_grad():
        cache.rollback((1, 7, 9), torch.tensor([2, 1, 0]))
        block = torch.randn(3, 9, 1, 4, dtype=torch.bfloat16)
        for layer in range(2):
            cache.append((1, 7, 9), layer, block, -block, counts=torch.tensor([9, 2, 2]))
            actual = cache.slice_rows((7, 1, 9), layer)
            torch.testing.assert_close(actual.k[0, 0], key[0, 0])
            torch.testing.assert_close(actual.k[0, 1:3], block[1, :2])
            torch.testing.assert_close(actual.k[1, :2], key[1, :2])
            torch.testing.assert_close(actual.k[1, 2:11], block[0])
            torch.testing.assert_close(actual.k[2, :2], block[2, :2])
            assert not actual.k[~actual.mask].any()
    assert cache._k.shape[1] == 16


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_mla_attention_after_batched_rollback_and_overwrite(dtype):
    torch.manual_seed(39)
    module = DraftMLAAttention(tiny(attention_window=8), layout=DraftParallelLayout(1, 0)).to(dtype)
    cache = MLADraftKVCacheStore(8, rollback_tokens=5)
    cache.allocate((7, 2, 9), 1, module.kv_rank, module.rope_dim, dtype, 'cpu')
    hidden = torch.randn(3, 20, 16, dtype=dtype)
    key, rope = module.project_kv(hidden, torch.arange(20).expand(3, -1))
    cache.append((7, 2, 9), 0, key, rope, counts=torch.tensor([20, 5, 0]))
    cache.rollback((9, 7, 2), torch.tensor([0, 17, 2]))
    positions = cache.lengths((9, 7, 2))[:, None] + torch.arange(3)
    block = torch.randn(3, 3, 16, dtype=dtype)
    key, rope = module.project_kv(block, positions)
    cache.append((9, 7, 2), 0, key, rope, counts=torch.tensor([0, 1, 3]))
    context = cache.slice_rows((2, 9, 7))
    positions = context.lengths[:, None] + torch.arange(3)
    expected = per_row_attention(module, block, positions, context)
    actual = module(block, positions, context=context)
    torch.testing.assert_close(actual, expected, rtol=0.01 if dtype == torch.bfloat16 else 1e-5,
                               atol=0.005 if dtype == torch.bfloat16 else 1e-6)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('special', ['random', 'ties', 'nan', 'negative_inf', 'positive_inf'])
@pytest.mark.parametrize('batch', [0, 3])
def test_eagle_greedy_mapping_matches_argmax_or_rejects_corruption(dtype, special, batch):
    cfg = config_for('eagle3', vocab_size=201088, draft_vocab_size=7)
    head = Eagle3DraftHead(cfg).to(dtype)
    head.d2t.copy_(torch.tensor([88, 2, 900, 7, 42, 1000, 0]))
    logits = torch.randn(batch, 1, 7, dtype=dtype)
    if special == 'ties':
        logits.zero_()
    elif special == 'negative_inf':
        logits.fill_(-torch.inf)
    elif special == 'nan':
        logits[..., 0] = logits[..., 3] = torch.nan
    elif special == 'positive_inf':
        logits[..., 0] = logits[..., 3] = torch.inf
    hidden = torch.randn(batch, 1, cfg.hidden_size, dtype=dtype)
    with patch.object(head.lm_head, 'forward', return_value=logits):
        if batch and special in ('nan', 'negative_inf', 'positive_inf'):
            message = {'nan': 'NaN', 'negative_inf': 'finite', 'positive_inf': r'\+inf'}[special]
            with pytest.raises(RuntimeError, match=message):
                head.greedy_project(hidden, None)
            return
        expected = head.project(hidden, None).argmax(-1)
        with patch.object(head, 'project', side_effect=AssertionError('global vocabulary scatter')):
            actual = head.greedy_project(hidden, None)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_eagle_greedy_proposal_uses_reduced_projection_and_no_probs():
    algorithm, _ = build('eagle3', cfg=config_for('eagle3', draft_vocab_size=7))
    state = make_state(algorithm.cfg, b=2)
    view = make_view(state, 3)
    prime(algorithm, state)
    with patch.object(algorithm.head, 'project', side_effect=AssertionError('full logits')):
        result = algorithm.propose(view, state.hidden_taps, state.last_tokens)
    assert result.tokens.shape == (2, 3)
    assert result.draft_probs is None


def test_cuda_sdpa_contract_keeps_native_kv_dtype_without_gpu(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    calls = []

    def sdpa(query, key, value, **kwargs):
        calls.append((query.shape, key.shape, query.dtype, key.dtype, value.dtype, kwargs['enable_gqa']))
        return torch.empty_like(query)

    # FakeTensor carries CUDA metadata only. The autouse fixture forbids CUDA
    # initialization, and SDPA is replaced before any backend can execute.
    with FakeTensorMode(), monkeypatch.context() as guard:
        guard.setattr(F, 'scaled_dot_product_attention', sdpa)
        q = torch.empty(8, 3, 16, 64, dtype=torch.bfloat16, device='cuda')
        k = torch.empty(8, 1024, 4, 64, dtype=torch.bfloat16, device='cuda')
        mask = torch.empty(8, 3, 1024, dtype=torch.bool, device='cuda')
        result = attend(q, k, k, mask)
        assert result.shape == q.shape
    assert calls == [(torch.Size([8, 16, 3, 64]), torch.Size([8, 4, 1024, 64]),
                      torch.bfloat16, torch.bfloat16, torch.bfloat16, True)]


def test_native_mtp_cursor_crosses_inference_mode_without_gpu():
    from unittest.mock import Mock
    from batchgen.models.spec_verify_contexts import NativePagedDraftCache

    with torch.inference_mode():
        cache = NativePagedDraftCache(model=SimpleNamespace(), max_rows=2, max_tokens=128, device='cpu')
        cache.manager = SimpleNamespace(allocate_pages_for_sequences=Mock(), rebuild_page_table=Mock())
        cache.prepare_rows({7: 64, 2: 64}, token_budget=128)
        cache.allocate((7, 2))
        cache.append((7, 2), 0, torch.empty(2, 4, 1, 4))
    assert not torch.is_inference(cache._lengths)
    with torch.no_grad():
        cache.rollback((2, 7), torch.tensor([1, 2]))
        cache.append((7, 2), 0, torch.empty(2, 3, 1, 4), counts=torch.tensor([1, 2]))
    torch.testing.assert_close(cache.lengths((7, 2)), torch.tensor([3, 3]))
