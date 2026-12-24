"""CPU operation-count and exact-state regressions; no latency measurements."""

from types import SimpleNamespace

import pytest
import torch

from batchgen.speculative.algorithms.common import Attention, attend
from batchgen.speculative.algorithms.draft_kv import (
    DraftKVCacheStore,
    DraftKVSlice,
)
from tests.speculative.test_stage5_algorithms import build, config_for


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("GPU execution or host read in CPU regression")
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize("name", ["eagle3", "dflash", "mtp", "dfly"])
def test_greedy_sampling_never_builds_full_vocab_probabilities(name, monkeypatch):
    algorithm, _ = build(name)
    algorithm.sampling_parameters = tuple(torch.ones(4) for _ in range(3))
    def forbidden(*args, **kwargs):
        raise AssertionError("greedy sampling must not normalize or sort vocabulary")
    monkeypatch.setattr(algorithm, "_probabilities", forbidden)
    logits = torch.arange(algorithm.cfg.vocab_size).float().expand(4, 10, -1)
    tokens, probabilities = algorithm._sample(logits)
    assert probabilities is None
    torch.testing.assert_close(tokens, torch.full((4, 10), algorithm.cfg.vocab_size - 1))


@pytest.mark.parametrize("name", ["eagle3", "dflash", "mtp", "dfly"])
def test_mixed_temperature_dp_groups_keep_sampling_collectives_within_tp(name, monkeypatch):
    from batchgen.worker.spec_serving_stepper import SpecServingControl
    from tests.speculative.test_stage5_algorithms import (
        DEPTH,
        make_state,
        make_view,
        prime,
        verified,
    )

    groups, calls, results = [object(), object()], [], []
    def broadcast(samples, *, src, group):
        assert group is groups[1] and src == 2
        calls.append((src, group))
        samples.fill_(0.42)
    monkeypatch.setattr(torch.distributed, 'broadcast', broadcast)
    monkeypatch.setattr(torch.distributed, 'all_gather',
                        lambda *a, **kw: pytest.fail('world sampling collective'))
    for rank in range(4):
        mode = 'greedy' if rank < 2 else 'stochastic'
        algorithm, _ = build(name, sampling=mode)
        ctl = SpecServingControl(world_size=4, process_group=object(), tp_size=2,
            tp_group=groups[rank // 2], rank=rank, max_draft_k=DEPTH[name],
            bind_counts=lambda **kw: None, begin_forward=lambda: None, end_forward=lambda: None)
        algorithm.uniform = ctl.uniform
        # DP group 0 is wholly greedy; group 1 includes both a greedy row
        # and a stochastic row. Replicas of each group use identical draws.
        algorithm.sampling_parameters = (
            torch.tensor([0., 0.] if rank < 2 else [0., 0.7]),
            torch.ones(2), torch.zeros(2, dtype=torch.int64),
        )
        state = make_state(algorithm.cfg, b=2)
        prime(algorithm, state)
        view = make_view(state, DEPTH[name])
        proposal = algorithm.propose(view, state.hidden_taps, state.last_tokens)
        verify = verified(algorithm.cfg, proposal)
        accepted = algorithm.accept(proposal, verify, view)
        algorithm.on_commit(view, accepted, verify)
        if rank < 2:
            assert not calls
        else:
            assert calls
            assert (proposal.draft_probs[0] > 0).sum(-1).tolist() == [1] * DEPTH[name]
        results.append((proposal.tokens, accepted.tokens, accepted.counts))
    for left, right in ((0, 1), (2, 3)):
        for a, b in zip(results[left], results[right], strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("sink_enabled", [False, True])
def test_math_sdpa_tiles_preserve_group_order_and_query_masks(monkeypatch, sink_enabled):
    from batchgen.speculative.algorithms import common

    q = torch.randn(2, 5, 6, 4)
    k = torch.randn(2, 7, 3, 4)
    v = torch.randn(2, 7, 3, 2)
    mask = torch.rand(2, 5, 7) > 0.5
    mask[:, 2] = False
    sink = torch.randn(6) if sink_enabled else None
    expected = attend(q, k, v, mask, sink=sink)
    # Force two KV groups and two queries per tile, with both tails partial.
    keys = 7 + int(sink_enabled)
    monkeypatch.setattr(common, "_SDPA_KV_ELEMENTS", 2 * keys * 2 * 6)
    monkeypatch.setattr(common, "_SDPA_SCORE_ELEMENTS", 2 * keys * 4 * 2)
    torch.testing.assert_close(attend(q, k, v, mask, sink=sink), expected)


@pytest.mark.parametrize("width", [1, 4, 10])
@pytest.mark.parametrize("sink_enabled", [False, True])
def test_attention_groups_heads_without_changing_fp32_softmax(monkeypatch, width, sink_enabled):
    generator = torch.Generator().manual_seed(17)
    q = torch.randn(1, width, 64, 64, generator=generator)
    k = torch.randn(1, 1408, 8, 64, generator=generator)
    v = torch.randn(1, 1408, 8, 64, generator=generator)
    mask = torch.arange(1408)[None, None, :] <= (1036 + torch.arange(width))[None, :, None]
    sink = torch.linspace(-1, 1, 64) if sink_enabled else None
    calls = []
    sdpa = torch.nn.functional.scaled_dot_product_attention
    def record(*args, **kwargs):
        calls.append(tuple(args[0].shape))
        assert all(t.dtype == torch.float32 for t in args[:3])
        return sdpa(*args, **kwargs)
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", record)
    actual = attend(q, k, v, mask, sink=sink)
    assert calls == [(1, 64, width, 64)]
    keys, values = (x.repeat_interleave(8, dim=2).transpose(1, 2) for x in (k, v))
    scores = (q.transpose(1, 2) @ keys.transpose(-1, -2) / 8).masked_fill(~mask[:, None], -torch.inf)
    if sink is not None:
        scores = torch.cat((scores, sink[None, :, None, None].expand(1, 64, width, 1)), -1)
        values = torch.nn.functional.pad(values, (0, 0, 0, 1))
    expected = (scores.softmax(-1) @ values).transpose(1, 2)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ragged_attention_projects_batch_once_and_preserves_rows(dtype):
    cfg = config_for("eagle3")
    attention = Attention(cfg).to(dtype=dtype)
    hidden = torch.randn(4, 10, cfg.hidden_size).to(dtype)
    positions = torch.arange(10)[None] + torch.tensor([63, 64, 65, 128])[:, None]
    rows = tuple(DraftKVSlice(
        torch.randn(1, capacity, 1, 4).to(dtype),
        torch.randn(1, capacity, 1, 4).to(dtype), torch.tensor([length]),
    ) for capacity, length in [(64, 63), (128, 64), (128, 65), (192, 128)])
    with torch.no_grad():
        reference = [attention(hidden[i:i+1], positions[i:i+1], context=row) for i, row in enumerate(rows)]
        counts = {name: 0 for name in ("q_proj", "k_proj", "v_proj", "o_proj")}
        def count(name):
            def hook(module, args, output):
                counts[name] += 1
            return hook
        handles = [getattr(attention, name).register_forward_hook(count(name)) for name in counts]
        context = DraftKVSlice(
            torch.cat([torch.nn.functional.pad(row.k, (0, 0, 0, 0, 0, 192 - row.k.shape[1])) for row in rows]),
            torch.cat([torch.nn.functional.pad(row.v, (0, 0, 0, 0, 0, 192 - row.v.shape[1])) for row in rows]),
            torch.cat([row.lengths for row in rows]))
        actual = attention(hidden, positions, context=context)
        for handle in handles:
            handle.remove()
    assert set(counts.values()) == {1}
    for value, expected in zip(actual, zip(*reference)):
        torch.testing.assert_close(value, torch.cat(expected), atol=0.008 if dtype == torch.bfloat16 else 1e-6,
                                   rtol=0.008 if dtype == torch.bfloat16 else 1e-5)


@pytest.mark.parametrize("width", [4, 10])
@pytest.mark.parametrize("capacity", [3, 64, 1408])
def test_draft_append_touches_only_block_and_preserves_capacity_tail(monkeypatch, width, capacity):
    cache = DraftKVCacheStore(max_tokens=2048)
    cache.reserve(1, 1, 1, 2, torch.float32, "cpu")
    cache.prepare_rows({7: capacity})
    cache.allocate((7,), 1, 1, 2, torch.float32, "cpu")
    prefix = max(0, capacity - 2)
    if prefix:
        values = torch.arange(prefix * 2).reshape(1, prefix, 1, 2).float()
        cache.append((7,), 0, values, -values)
    before = cache.slice_active((7,))
    values = torch.arange(width * 2).reshape(1, width, 1, 2).float() + 100
    select, copy = torch.Tensor.index_select, torch.Tensor.index_copy_
    selections, destinations = [], []
    def record_select(tensor, dim, indices):
        selections.append(indices.numel())
        return select(tensor, dim, indices)
    def record_copy(tensor, dim, indices, source):
        destinations.append(indices.clone())
        return copy(tensor, dim, indices, source)
    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "index_select", record_select)
        guard.setattr(torch.Tensor, "index_copy_", record_copy)
        cache.append((7,), 0, values, -values, counts=torch.tensor([2]))
        # Full-cache, zero-width append must preserve even wrapped locations.
        cache.append((7,), 0, values, -values, counts=torch.tensor([0]))
    assert max(selections) <= width
    assert all(len(indices.unique()) == len(indices) for indices in destinations)
    actual = cache.slice_active((7,))
    expected = before.k.clone()
    expected[:, prefix:prefix + 2] = values[:, :2]
    torch.testing.assert_close(actual.k, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual.v, -expected, atol=0, rtol=0)
    assert actual.lengths.tolist() == [prefix + 2]


@pytest.mark.parametrize("k", [3, 9])
def test_twelve_steps_draft_kv_and_tap_gathers_cross_pages(k):
    cfg = config_for("eagle3", max_draft_k=k)
    algorithm, _ = build("eagle3", cfg=cfg)
    starts = torch.linspace(1036, 1348, 32).long()
    width = k + 1
    for rank in range(8):
        ids = tuple(range(rank * 4, rank * 4 + 4))
        lengths = starts[list(ids)].clone()
        cache = DraftKVCacheStore(max_tokens=1536)
        cache.allocate(ids, 1, 1, 2, torch.float32, "cpu")
        seed = torch.arange(1348 * 2).reshape(1, 1348, 1, 2).float().expand(4, -1, -1, -1)
        cache.append(ids, 0, seed, -seed, counts=lengths)
        expected = cache.slice_active(ids).k.clone()
        view = SimpleNamespace(state=SimpleNamespace(batch_key=ids, row_epochs=ids))
        for iteration in range(12):
            counts = (torch.arange(4) + iteration).remainder(width) + 1
            block = torch.arange(4 * width * 2).reshape(4, width, 1, 2).float() + iteration * 1000
            base = cache.lengths(ids).clone()
            cache.append(ids, 0, block, -block)
            cache.rollback(ids, base + counts)
            for row, count in enumerate(counts):
                expected[row, lengths[row]:lengths[row] + count] = block[row, :count]
            lengths += counts
            actual = cache.slice_active(ids)
            torch.testing.assert_close(actual.k, expected, atol=0, rtol=0)
            torch.testing.assert_close(actual.v, -expected, atol=0, rtol=0)
            torch.testing.assert_close(actual.lengths, lengths)
            taps = {layer: torch.arange(4 * width * cfg.hidden_size).reshape(4, width, cfg.hidden_size).float()
                    for layer in cfg.hidden_state_layers}
            algorithm._save_taps(view, taps, counts, initial=iteration == 0)
            for row, sid in enumerate(ids):
                for layer in taps:
                    torch.testing.assert_close(algorithm._rows[sid][1][layer], taps[layer][row, counts[row] - 1])


def test_draft_boundary_growth_retains_rows_and_checks_total_budget():
    cache = DraftKVCacheStore(max_tokens=256)
    cache.reserve(3, 2, 1, 2, torch.float32, "cpu")
    cache.prepare_rows({1: 64, 2: 64}, token_budget=128)
    cache.allocate((1, 2), 2, 1, 2, torch.float32, "cpu")
    values = torch.randn(2, 63, 1, 2)
    for layer in range(2):
        cache.append((1, 2), layer, values, -values)
    with pytest.raises(ValueError, match="token budget"):
        cache.prepare_rows({1: 128, 2: 64}, token_budget=128)
    assert cache._records[1].k.shape[1] == 64
    cache.prepare_rows({2: 64, 1: 128, 3: 64}, token_budget=256)
    cache.allocate((3,), 2, 1, 2, torch.float32, "cpu")
    # Retired-boundary repacking may move storage; committed KV and lengths survive.
    for layer in range(2):
        actual = cache.slice_active((2, 1), layer)
        torch.testing.assert_close(actual.k[:, :63], values.flip(0))
        assert not bool(actual.k[:, 63:].any())
        torch.testing.assert_close(actual.lengths, torch.tensor([63, 63]))
    with pytest.raises(ValueError, match="shrink"):
        cache.prepare_rows({1: 64, 2: 64, 3: 64})


def test_sliding_mla_boundary_preserves_absolute_cursor_and_ring():
    from batchgen.speculative.algorithms.draft_kv import MLADraftKVCacheStore
    cache = MLADraftKVCacheStore(max_tokens=64, rollback_tokens=10)
    cache.reserve(2, 1, 4, 2, torch.float32, "cpu")
    cache.prepare_rows({5: 128})
    cache.allocate((5,), 1, 4, 2, torch.float32, "cpu")
    latent, rope = torch.randn(1, 128, 4), torch.randn(1, 128, 2)
    cache.append((5,), 0, latent, rope)
    record = cache._records[5]
    expected = (record.latent.clone(), record.rope_key.clone(), record.ends.clone(), record.floors.clone())
    cache.prepare_rows({8: 64, 5: 192})
    cache.allocate((8,), 1, 4, 2, torch.float32, "cpu")
    assert cache._records[5] is record
    for value, before in zip((record.latent, record.rope_key, record.ends, record.floors), expected):
        torch.testing.assert_close(value, before, atol=0, rtol=0)


@pytest.mark.parametrize("activation_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_dfly_norm_matches_native_hy_precision(activation_dtype, weight_dtype):
    from batchgen.models.hy.hy_v4.model import HyV4RMSNorm
    from batchgen.speculative.algorithms.mtp import DflyRMSNorm

    native = HyV4RMSNorm(32, eps=1e-6).to(dtype=weight_dtype)
    draft = DflyRMSNorm(32, eps=1e-6).to(dtype=weight_dtype)
    generator = torch.Generator().manual_seed(23)
    with torch.no_grad():
        native.weight.copy_(torch.randn(32, generator=generator))
        draft.weight.copy_(native.weight)
        values = torch.randn(4, 10, 32, generator=generator).to(activation_dtype)
        actual = draft(values)
        assert actual.dtype == activation_dtype
        assert draft.weight.dtype == weight_dtype
        torch.testing.assert_close(actual, native(values), atol=0, rtol=0)
