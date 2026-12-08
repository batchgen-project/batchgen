"""CPU parity and operation contracts for speculative steady-state work."""
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from tests.triton_cpu_stub import install_triton_cpu_stub

install_triton_cpu_stub()

from batchgen.kv_cache.kda_state_gpu_manager import KDAStateGPUConfig, KDAStateGPUManager
from batchgen.models.spec_verify_contexts import NativePagedDraftCache
from batchgen.speculative.algorithms.common import Rotary
from batchgen.speculative.algorithms.dflash import DFlash2Algorithm, DFlash2CandidateSelector
from batchgen.speculative.algorithms.mtp import DflyTargetKV, HyV4DflyHead
from batchgen.worker.spec_serving_stepper import SpecServingControl
from tests.speculative.test_dflash2 import tiny
from tests.speculative.test_stage5_algorithms import build, config_for


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("GPU execution forbidden")
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def selector_reference(selector, hidden, logits, anchors, temperatures, greedy):
    unary, candidates = logits.float().topk(selector.top_k, dim=-1)
    projected = selector.hidden_projection(hidden)
    previous = anchors
    tokens, distributions = [], []
    for step in range(logits.shape[1]):
        scores = unary[:, step] + torch.einsum(
            "br,bcr->bc", selector.predecessor_codebook[previous] * projected[:, step],
            selector.successor_codebook[candidates[:, step]],
        ).float()
        probabilities = (scores / temperatures.clamp_min(torch.finfo(torch.float32).tiny)[:, None]).softmax(-1)
        index = (0.42 >= probabilities.cumsum(-1)).sum(-1).clamp_max(selector.top_k - 1)
        index = torch.where(greedy, scores.argmax(-1), index)
        probabilities = torch.where(greedy[:, None], F.one_hot(index, selector.top_k).float(), probabilities)
        previous = candidates[:, step].gather(-1, index[:, None]).squeeze(-1)
        tokens.append(previous)
        distributions.append(torch.zeros_like(logits[:, step], dtype=torch.float32).scatter(
            -1, candidates[:, step], probabilities))
    return torch.stack(tokens, 1), torch.stack(distributions, 1)


@pytest.mark.parametrize("temperatures", [(0., 0.), (0., 0.7), (0.8, 1.3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dflash2_host_mode_controls_probabilities_and_tp_broadcast(monkeypatch, temperatures, dtype):
    torch.manual_seed(412)
    cfg = tiny()
    selector = DFlash2CandidateSelector(cfg).to(dtype)
    with torch.no_grad():
        selector.predecessor_codebook.normal_(std=0.6)
        selector.successor_codebook.normal_(std=0.6)
    hidden = torch.randn(2, 4, cfg.hidden_size).to(dtype)
    logits = torch.randn(2, 4, cfg.vocab_size).to(dtype)
    anchors = torch.tensor([2, 9])
    temperature = torch.tensor(temperatures)
    greedy = temperature <= 0
    expected_tokens, expected_probs = selector_reference(selector, hidden, logits, anchors, temperature, greedy)
    broadcasts = []
    control = SpecServingControl(world_size=8, process_group=object(), tp_size=8,
        bind_counts=lambda **kw: None, begin_forward=lambda: None, end_forward=lambda: None,
        max_draft_k=4, rank=3, tp_group=object())
    monkeypatch.setattr(torch, "rand", lambda shape, **kw: torch.full(shape, 0.42, **kw))
    monkeypatch.setattr(torch.distributed, "broadcast", lambda x, **kw: broadcasts.append((x.shape, kw)))

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.candidate_selector = selector

        def forward(self, *args, **kwargs):
            return F.pad(hidden, (0, 0, 1, 0)), F.pad(logits, (0, 0, 1, 0))

    # The same host mode used by serving admission also drives acceptance.
    mode = "stochastic" if any(t > 0 for t in temperatures) else "greedy"
    algorithm = DFlash2Algorithm(cfg=cfg, sampling=mode)
    algorithm.device = torch.device("cpu")
    algorithm.head = Head()
    algorithm.target_embed_tokens = algorithm.target_lm_head = None
    algorithm.sampling_parameters = (temperature, torch.ones(2), torch.zeros(2, dtype=torch.int64))
    algorithm.uniform = control.uniform
    monkeypatch.setattr(algorithm, "_begin", lambda view: (7, 2))
    view = NS(draft_k=4, state=NS(cache_seqlens=torch.tensor([12, 30])))
    if mode == "greedy":
        def no_probabilities(*args, **kwargs):
            raise AssertionError("greedy selector must not allocate or normalize probabilities")
        monkeypatch.setattr(torch, "zeros_like", no_probabilities)
        monkeypatch.setattr(torch.Tensor, "softmax", no_probabilities)
    proposal = algorithm.propose(view, {}, anchors)
    torch.testing.assert_close(proposal.tokens, expected_tokens, rtol=0, atol=0)
    if mode == "greedy":
        assert proposal.draft_probs is None
        assert broadcasts == []
    else:
        torch.testing.assert_close(proposal.draft_probs, expected_probs, rtol=0, atol=0)
        assert len(broadcasts) == 4
        assert all(shape == (2, 1) and kw == dict(src=0, group=control.tp_group)
                   for shape, kw in broadcasts)


@pytest.mark.parametrize("batch,width", [(0, 4), (2, 0)])
def test_greedy_selector_empty_shapes(batch, width):
    selector = DFlash2CandidateSelector(tiny())
    def forbidden(*args, **kwargs):
        raise AssertionError("greedy selector requested random draws")
    tokens, probs = selector(torch.empty(batch, width, 16), torch.empty(batch, width, 40),
        torch.zeros(batch, dtype=torch.long), temperature=None, uniform=forbidden,
        greedy=None, sampling="greedy")
    assert tokens.shape == (batch, width) and probs is None


class PageManager:
    def allocate_pages_for_sequences(self, ids, capacities):
        pass

    def rebuild_page_table(self, ids):
        pass

    def clear_page_table(self):
        pass

    def free_pages_for_sequences(self, ids):
        pass


def native_cache(capacities):
    cache = NativePagedDraftCache(model=None, max_rows=8, max_tokens=128, device="cpu")
    cache.manager = PageManager()
    cache.prepare_rows(capacities)
    cache.allocate(tuple(capacities))
    return cache


@pytest.mark.parametrize("batch", [0, 1, 3, 8])
def test_native_cursor_batch_matches_scalar_commit_and_rollback(monkeypatch, batch):
    ids = tuple(range(batch))
    cache = native_cache(dict.fromkeys(ids, 64))
    base = torch.arange(batch, dtype=torch.int64) + 2
    cache.append(ids, 0, torch.empty(batch, batch + 2, 1, 1), counts=base)
    metadata = cache._cursors(ids)
    calls = []
    original = torch.Tensor.index_copy_
    def record(tensor, dim, indices, source):
        calls.append(source.shape)
        return original(tensor, dim, indices, source)
    monkeypatch.setattr(torch.Tensor, "index_copy_", record)
    counts = torch.arange(batch, dtype=torch.int64).remainder(3) * 2  # zero, partial, full
    for _ in range(3):
        cache.append(ids, 0, torch.empty(batch, 4, 1, 1))
        cache.rollback(ids, base)
        cache.append(ids, 0, torch.empty(batch, 4, 1, 1), counts=counts)
        base += counts
        assert cache._cursors(ids) is metadata
        torch.testing.assert_close(cache.lengths(ids), base, rtol=0, atol=0)
    assert calls == [(batch,)] * 9


def test_native_cursor_membership_capacity_and_failure_contracts(monkeypatch):
    cache = native_cache({7: 4, 2: 7})
    cache.append((7, 2), 0, torch.empty(2, 3, 1, 1), counts=torch.tensor([2, 3]))
    old = cache._cursors((7, 2))
    cache.prepare_rows({2: 7, 7: 8, 9: 4})
    cache.allocate((9,))
    cache.bind_slots((9, 7, 2))
    assert cache.slot_indices((9, 7, 2)).tolist() == [2, 1, 0]
    assert cache.lengths((9, 7, 2)).tolist() == [0, 2, 3]
    assert cache._cursors((7, 2)) is not old
    checks = []
    original = torch._assert_async
    def record(value, message):
        checks.append(message)
        return original(value, message)
    monkeypatch.setattr(torch, "_assert_async", record)
    cache.append((9, 7, 2), 0, torch.empty(3, 2, 1, 1))
    assert checks == ["native draft row exceeds admitted page capacity"]
    before = cache.lengths((9, 7, 2))
    with pytest.raises(RuntimeError, match="capacity"):
        cache.append((9, 7, 2), 0, torch.empty(3, 3, 1, 1))
    torch.testing.assert_close(cache.lengths((9, 7, 2)), before)
    with pytest.raises(RuntimeError, match="truncate"):
        cache.rollback((9, 7, 2), before + 1)
    with pytest.raises(RuntimeError, match="counts"):
        cache.append((9, 7, 2), 0, torch.empty(3, 2, 1, 1), counts=torch.tensor([-1, 0, 1]))
    with pytest.raises(ValueError, match="integer"):
        cache.rollback((9, 7, 2), before.float())
    cache.evict((7,))
    cache.prepare_rows({2: 7, 9: 4, 8: 8})
    cache.allocate((8,))
    assert cache.lengths((8, 9, 2)).tolist() == [0, 2, 5]


def test_autoregressive_base_snapshot_uses_one_batch_clone(monkeypatch):
    algorithm, _ = build("mtp")
    algorithm.cache = native_cache({7: 8, 2: 8, 9: 8})
    monkeypatch.setattr(algorithm, "_begin", lambda view: (7, 2, 9))
    calls = []
    original = torch.Tensor.clone
    def record(tensor, *args, **kwargs):
        calls.append(tensor.shape)
        return original(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "clone", record)
    algorithm.propose(NS(draft_k=0), {}, torch.zeros(3, dtype=torch.int64))
    assert calls == [(3,)]
    algorithm.cache.append((7, 2, 9), 0, torch.empty(3, 1, 1, 1))
    assert torch.stack(list(algorithm._bases.values())).tolist() == [0, 0, 0]
    assert len({x.untyped_storage().data_ptr() for x in algorithm._bases.values()}) == 1


def test_kda_slots_reuse_view_and_refresh_at_binding_epochs(monkeypatch):
    manager = KDAStateGPUManager(config=KDAStateGPUConfig(num_kda_layers=1,
        num_state_items=4, num_heads=1, head_dim=2, cuda_graph_max_slots=4), device="cpu")
    manager.initialize()
    assert manager.get_prepared_state_slots().shape == (0,)
    manager.allocate_state_items_for_sequences((7, 2, 9))
    first = manager.prepare_decode_step((7, 2))
    address = first.data_ptr()
    def forbidden(*args, **kwargs):
        raise AssertionError("unchanged KDA binding must not stage a tensor")
    with monkeypatch.context() as guard:
        guard.setattr(torch, "as_tensor", forbidden)
        assert manager.prepare_decode_step([7, 2]) is first
        assert manager.get_prepared_state_slots() is first
    reordered = manager.prepare_decode_step((2, 7))
    assert reordered is not first and reordered.data_ptr() == address
    assert reordered.tolist() == [manager.get_sequence_state_item(sid) for sid in (2, 7)]
    manager.prepare_decode_step((9,))
    assert manager._prepared_state_slots[1:].tolist() == [-1, -1, -1]
    previous = manager.prepare_decode_step((7, 2))
    manager.release_sequence_states((7,))
    with pytest.raises(KeyError):
        manager.prepare_decode_step((7, 2))
    manager.allocate_state_item(8)
    manager.allocate_state_item(7)
    rebound = manager.prepare_decode_step((7, 2))
    assert rebound is not previous and rebound.data_ptr() == address
    assert rebound.tolist() == [manager.get_sequence_state_item(sid) for sid in (7, 2)]
    empty = manager.prepare_decode_step(())
    assert manager.prepare_decode_step(()) is empty and empty.numel() == 0
    assert manager._prepared_state_slots.tolist() == [-1] * 4


def uncached_rotary(rope, x, positions):
    powers = rope.theta ** (torch.arange(0, rope.dim, 2, dtype=torch.float32) / rope.dim)
    frequency = 1.0 / powers
    if rope.rope_type == "linear":
        frequency = frequency / rope.factor
    elif rope.rope_type == "yarn":
        low, high = rope.yarn_low, rope.yarn_high
        if low == high:
            high += 0.001
        ramp = ((torch.arange(rope.dim // 2, dtype=torch.float32) - low) / (high - low)).clamp(0, 1)
        extrapolation = 1 - ramp
        frequency = 1 / (rope.factor * powers) * (1 - extrapolation) + 1 / powers * extrapolation
    elif rope.rope_type == "llama3":
        wavelength = 2 * torch.pi / frequency
        smooth = (rope.original_context / wavelength - rope.low_freq_factor) / (rope.high_freq_factor - rope.low_freq_factor)
        mixed = (1 - smooth) * frequency / rope.factor + smooth * frequency
        frequency = torch.where(wavelength > rope.original_context / rope.low_freq_factor,
            frequency / rope.factor, torch.where(wavelength < rope.original_context / rope.high_freq_factor, frequency, mixed))
    angles = positions.float()[..., None, None] * frequency
    cos, sin = angles.cos() * rope.attention_factor, angles.sin() * rope.attention_factor
    a, b = (x[..., ::2], x[..., 1::2]) if rope.interleaved else x.chunk(2, dim=-1)
    left, right = a.float() * cos - b.float() * sin, b.float() * cos + a.float() * sin
    return (torch.stack((left, right), -1).flatten(-2) if rope.interleaved else torch.cat((left, right), -1)).to(x.dtype)


@pytest.mark.parametrize("kind", ["default", "linear", "llama3", "yarn"])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rotary_caches_exact_fp32_frequencies(monkeypatch, kind, interleaved, dtype):
    rope = Rotary(16, theta=50000, factor=32, rope_type=kind, interleaved=interleaved,
                  original_context=32768, truncate=False).to(dtype)
    positions = torch.tensor([[0, 1, 32768, 1048575]])
    x = torch.randn(1, 4, 3, 16).to(dtype)
    expected = uncached_rotary(rope, x, positions)
    actual = rope(x, positions)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    frequency = rope._inv_freq(x.device)
    assert frequency.dtype == torch.float32
    def forbidden(*args, **kwargs):
        raise AssertionError("cached forward recomputed frequency indices")
    with monkeypatch.context() as guard:
        guard.setattr(torch, "arange", forbidden)
        assert rope._inv_freq(x.device) is frequency
        torch.testing.assert_close(rope(x, positions), expected, rtol=0, atol=0)
    assert not rope.state_dict()
    rope.to(torch.bfloat16)
    assert not rope._frequency_cache
    torch.testing.assert_close(rope(x, positions), expected, rtol=0, atol=0)
    assert rope._inv_freq(x.device).dtype == torch.float32
    rope.factor = 8
    torch.testing.assert_close(rope(x, positions), uncached_rotary(rope, x, positions), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("batch", [0, 1, 4])
def test_dfly_batches_non_attention_ops_preserving_sink_and_sparse_rows(dtype, causal, batch):
    torch.manual_seed(721)
    cfg = replace(config_for("dfly"), dfly_attn_causal=causal)
    head = HyV4DflyHead(cfg).to(dtype)
    for layer in head.layers:
        layer.self_attn.learnable_sink_param.data = torch.linspace(-1, 1, cfg.num_attention_heads)
    width, cached = cfg.dfly_block_size, 7
    embeddings = torch.randn(batch, width, cfg.hidden_size).to(dtype)
    target = torch.randn(batch, 1, cfg.hidden_size).to(dtype)
    positions = torch.arange(width)[None].expand(batch, -1) + 63
    contexts = [DflyTargetKV(torch.randn(batch, cached, cfg.kv_lora_rank).to(dtype),
        torch.randn(batch, cached, cfg.qk_rope_head_dim).to(dtype),
        torch.arange(cached)[None, None] < (torch.arange(batch)[:, None, None] + torch.arange(width)[None, :, None]))
        for _ in head.layers]
    # Previous row-by-row decoder execution, including sink and causal mask.
    with torch.no_grad():
        anchor = head.mtp_fusion(embeddings[:, :1], target)
        reference = torch.cat((anchor, embeddings[:, 1:]), 1)
        for layer, context in zip(head.layers, contexts):
            rows = [layer(reference[row:row + 1], positions[row:row + 1], DflyTargetKV(
                context.latent[row:row + 1], context.rope[row:row + 1], context.mask[row:row + 1]))
                for row in range(batch)]
            reference = torch.cat(rows) if rows else reference
        reference = head.final_norm(reference)
        counts = {}
        handles = []
        for name, module in head.named_modules():
            if not name.startswith("layers.") or not isinstance(module, nn.Linear) and "layernorm" not in name:
                continue
            if name.endswith("kv_b_proj"):
                continue  # Absorbed attention reads the weights directly.
            counts[name] = []
            def record(module, args, output, key=name):
                counts[key].append(args[0].shape[0])
            handles.append(module.register_forward_hook(record))
        before = [(c.latent.clone(), c.rope.clone(), c.mask.clone()) for c in contexts]
        actual = head(embeddings, target, positions, contexts)
        for handle in handles:
            handle.remove()
    assert counts and all(calls == ([] if batch == 0 and ".self_attn." in name else [batch])
                          for name, calls in counts.items())
    tolerance = 0.008 if dtype == torch.bfloat16 else 2e-6
    torch.testing.assert_close(actual, reference, atol=tolerance, rtol=tolerance)
    for context, saved in zip(contexts, before):
        for tensor, expected in zip((context.latent, context.rope, context.mask), saved):
            torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
