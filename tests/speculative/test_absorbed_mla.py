"""CPU comparisons against expanded KV attention, including score tiling."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from batchgen.contracts.spec_algorithm import DraftParallelLayout
from batchgen.speculative.algorithms import common
from batchgen.speculative.algorithms import mtp
from batchgen.speculative.algorithms.common import DraftMLAAttention, absorbed_mla, attend
from batchgen.speculative.algorithms.draft_kv import MLADraftKVSlice
from batchgen.speculative.algorithms.mtp import DflyMLA, DflyTargetKV
from tests.speculative.test_dflash2 import cpu_only as cpu_only, tiny
from tests.speculative.test_dflash2_batched import ScoreBudget, attention_inputs, per_row_attention, pack_mla_rows
from tests.speculative.test_stage5_algorithms import config_for


def naive_dfly(module, hidden, positions, context):
    """Original expanded projection and attend, independently of absorption."""
    cfg = module.cfg
    batch, width, _ = hidden.shape
    if batch == 0 or width == 0:
        return hidden.new_empty((batch, width, cfg.hidden_size))
    query = module.q_b_proj(module.q_a_layernorm(module.q_a_proj(hidden))).reshape(
        batch, width, cfg.num_attention_heads, cfg.qk_nope_head_dim + cfg.qk_rope_head_dim)
    q_nope, q_rope = query.split((cfg.qk_nope_head_dim, cfg.qk_rope_head_dim), -1)
    query = torch.cat((q_nope, module.rotary(q_rope, positions)), -1)
    latent, rope = module.kv_a_proj_with_mqa(hidden).split((cfg.kv_lora_rank, cfg.qk_rope_head_dim), -1)
    latent = torch.cat((context.latent, module.kv_a_layernorm(latent)), 1)
    rope = torch.cat((context.rope, module.rotary(rope.unsqueeze(2), positions).squeeze(2)), 1)
    local = torch.ones(batch, width, width, dtype=torch.bool)
    if cfg.dfly_attn_causal:
        local = local.tril()
    mask = torch.cat((context.mask, local), -1)
    rows = []
    for row in range(batch):
        expanded = module.kv_b_proj(latent[row:row + 1]).reshape(
            1, latent.shape[1], cfg.num_attention_heads, cfg.qk_nope_head_dim + cfg.v_head_dim)
        k_nope, value = expanded.split((cfg.qk_nope_head_dim, cfg.v_head_dim), -1)
        key = torch.cat((k_nope, rope[row:row + 1, :, None].expand(-1, -1, cfg.num_attention_heads, -1)), -1)
        rows.append(attend(query[row:row + 1], key, value, mask[row:row + 1],
                           sink=module.learnable_sink_param).flatten(-2))
    output = (torch.cat(rows).float() * torch.sigmoid(module.linear_gate(hidden).float())).to(hidden.dtype)
    return module.o_proj(output)


def check_parity(actual, expected, record_property, name):
    diff = (actual.float() - expected.float()).abs().max().item() if actual.numel() else 0.0
    record_property(name + '_' + str(actual.dtype), diff)
    tolerance = 1e-2 if actual.dtype == torch.bfloat16 else 1e-3
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    assert actual.dtype == expected.dtype


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('causal', [False, True])
@pytest.mark.parametrize('batch', [0, 1, 4, 32])
@pytest.mark.parametrize('cached', [0, 64, 256])
@pytest.mark.parametrize('sink_kind', ['positive', 'negative', 'mixed'])
@pytest.mark.parametrize('masked', [False, True])
@torch.no_grad()
def test_dfly_naive_parity(dtype, causal, batch, cached, sink_kind, masked, record_property):
    torch.manual_seed(721)
    cfg = replace(config_for('dfly'), dfly_attn_causal=causal)
    module = DflyMLA(cfg).to(dtype)
    sink = {'positive': [3.5, 3.5], 'negative': [-4., -4.], 'mixed': [3.5, -4.]}[sink_kind]
    module.learnable_sink_param.copy_(torch.tensor(sink))
    width = 7
    hidden = torch.randn(batch, width, cfg.hidden_size).to(dtype)
    positions = torch.arange(width)[None].expand(batch, -1) + cached
    mask = torch.rand(batch, width, cached) > 0.4
    if masked:
        mask.zero_()
    context = DflyTargetKV(torch.randn(batch, cached, cfg.kv_lora_rank).to(dtype),
                           torch.randn(batch, cached, cfg.qk_rope_head_dim).to(dtype), mask)
    before = tuple(t.clone() for t in (context.latent, context.rope, context.mask))
    expected = naive_dfly(module, hidden, positions, context)
    with patch.object(module.kv_b_proj, 'forward', side_effect=AssertionError('expanded KV')):
        actual = module(hidden, positions, context)
    check_parity(actual, expected, record_property, 'DflyMLA')
    for tensor, saved in zip((context.latent, context.rope, context.mask), before):
        torch.testing.assert_close(tensor, saved, atol=0, rtol=0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('batch', [0, 1, 4, 16])
@pytest.mark.parametrize('cache_kind', ['equal', 'ragged', 'empty'])
@pytest.mark.parametrize('window', [1, 8, 256])
@torch.no_grad()
def test_draft_naive_parity(dtype, batch, cache_kind, window, record_property):
    torch.manual_seed(913)
    module = DraftMLAAttention(tiny(attention_window=window), layout=DraftParallelLayout(1, 0)).to(dtype)
    hidden, positions, context = attention_inputs(batch, dtype, cache_kind)
    expected = per_row_attention(module, hidden, positions, context)
    with patch.object(module.kv_b_proj, 'forward', side_effect=AssertionError('expanded KV')):
        actual = module(hidden, positions, context=context)
    check_parity(actual, expected, record_property, 'DraftMLAAttention')


@pytest.mark.parametrize('sink_values', [None, (3.5, -4., 0.5, -1.)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('budget_lanes', [1, 3, 7, 28, 56])
@torch.no_grad()
def test_chunking_and_fully_masked_queries(monkeypatch, sink_values, dtype, budget_lanes):
    torch.manual_seed(552)
    batch, width, heads, keys, rank, nope, rope_dim, value = 4, 7, 4, 67, 8, 6, 4, 5
    qn = torch.randn(batch, width, heads, nope).to(dtype)
    qr = torch.randn(batch, width, heads, rope_dim).to(dtype)
    latent = torch.randn(batch, keys, rank).to(dtype)
    rope = torch.randn(batch, keys, rope_dim).to(dtype)
    weight = (torch.randn(heads, nope + value, rank) * 0.1).to(dtype)
    mask = torch.rand(batch, width, keys) > 0.4
    mask[0] = False
    sink = None if sink_values is None else torch.tensor(sink_values)
    kwargs = dict(scale=(nope + rope_dim) ** -0.5, sink=sink)
    single = absorbed_mla(qn, qr, latent, rope, weight, mask, **kwargs)
    expanded = torch.nn.functional.linear(latent, weight.flatten(0, 1)).reshape(batch, keys, heads, nope + value)
    kn, v = expanded.split((nope, value), -1)
    key = torch.cat((kn, rope[:, :, None].expand(-1, -1, heads, -1)), -1)
    expected = attend(torch.cat((qn, qr), -1), key, v, mask, sink=sink).flatten(-2)
    budget = budget_lanes * (keys + int(sink is not None))
    monkeypatch.setattr(common, '_MLA_SCORE_ELEMENTS', budget)
    with ScoreBudget(budget) as scores:
        chunked = absorbed_mla(qn, qr, latent, rope, weight, mask, **kwargs)
    assert len(scores.shapes) > 1
    torch.testing.assert_close(chunked, single, atol=1e-6, rtol=1e-6)
    tolerance = 1e-2 if dtype == torch.bfloat16 else 1e-3
    torch.testing.assert_close(chunked, expected, atol=tolerance, rtol=tolerance)
    assert torch.count_nonzero(chunked[0]) == 0
    assert torch.isfinite(chunked).all()


@pytest.mark.parametrize('kind', ['dfly', 'draft'])
@pytest.mark.parametrize('batch,width', [(0, 7), (4, 0)])
def test_empty_inputs_skip_projections_and_bias_is_rejected(kind, batch, width):
    module = DflyMLA(config_for('dfly')) if kind == 'dfly' else DraftMLAAttention(tiny(), layout=DraftParallelLayout(1, 0))
    hidden = torch.empty(batch, width, module.o_proj.out_features)
    positions = torch.empty(batch, width, dtype=torch.long)
    if kind == 'dfly':
        context = DflyTargetKV(torch.empty(batch, 0, 4), torch.empty(batch, 0, 2),
                               torch.empty(batch, width, 0, dtype=torch.bool))
    else:
        context = attention_inputs(batch, torch.float32, 'empty')[2]
    with patch.object(module.q_a_proj, 'forward', side_effect=AssertionError('empty projection')):
        assert module(hidden, positions, context=context).shape == hidden.shape
    module.kv_b_proj.bias = nn.Parameter(torch.zeros(module.kv_b_proj.out_features))
    with pytest.raises(AssertionError, match='bias-free'):
        module(hidden, positions, context=context)


@pytest.mark.parametrize('sink_present', [False, True])
@torch.no_grad()
def test_131k_context_tiles_a_single_sequence(sink_present):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        qn = torch.empty(1, 7, 128, 128, dtype=torch.bfloat16)
        qr = torch.empty(1, 7, 128, 64, dtype=torch.bfloat16)
        latent = torch.empty(1, 131072, 512, dtype=torch.bfloat16)
        rope = torch.empty(1, 131072, 64, dtype=torch.bfloat16)
        weight = torch.empty(128, 256, 512, dtype=torch.bfloat16)
        mask = torch.empty(1, 7, 131072, dtype=torch.bool)
        sink = torch.empty(128) if sink_present else None
        with ScoreBudget(common._MLA_SCORE_ELEMENTS) as scores:
            actual = absorbed_mla(qn, qr, latent, rope, weight, mask, scale=192 ** -0.5, sink=sink)
        assert actual.shape == (1, 7, 128 * 128)
        assert len(scores.shapes) > 1


def rounded_context_mla(q_nope, q_rope, latent, rope, weight, mask, *, scale, sink=None):
    """Candidate that rounds probabilities/context to the activation dtype."""
    nope = q_nope.shape[-1]
    uk, uv = weight[:, :nope], weight[:, nope:]
    query = torch.matmul(q_nope.transpose(1, 2), uk.unsqueeze(0))
    scores = (torch.matmul(query.float(), latent.float()[:, None].transpose(-1, -2))
              + torch.matmul(q_rope.float().transpose(1, 2), rope.float()[:, None].transpose(-1, -2))) * scale
    scores = scores.masked_fill(~mask[:, None], -torch.inf)
    if sink is not None:
        scores = torch.cat((scores, sink.float()[None, :, None, None].expand(
            q_nope.shape[0], -1, q_nope.shape[1], 1)), -1)
    probs = scores.softmax(-1)
    if sink is not None:
        probs = probs[..., :-1]
    context = torch.matmul(probs.to(latent.dtype), latent[:, None])
    return torch.matmul(context, uv.transpose(-1, -2)[None]).transpose(1, 2).flatten(-2)


@pytest.mark.parametrize('kind', ['dfly', 'draft'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('seed', [19, 113, 721])
@torch.no_grad()
def test_context_precision_candidates(monkeypatch, record_property, kind, dtype, seed):
    torch.manual_seed(seed)
    batch, width, cached = 4, 7, 64
    dimensions = dict(hidden_size=32, q_lora_rank=16, kv_lora_rank=32,
                      num_attention_heads=8, qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16)
    if kind == 'dfly':
        cfg = replace(config_for('dfly'), **dimensions)
        module = DflyMLA(cfg).to(dtype)
        module.learnable_sink_param.copy_(torch.linspace(-4, 3.5, 8))
    else:
        cfg = replace(tiny(attention_window=32), **dimensions)
        module = DraftMLAAttention(cfg, layout=DraftParallelLayout(1, 0)).to(dtype)
    hidden = torch.randn(batch, width, cfg.hidden_size).to(dtype)
    positions = torch.arange(cached, cached + width)[None].expand(batch, -1)
    latent = torch.randn(batch, cached, cfg.kv_lora_rank).to(dtype)
    rope = torch.randn(batch, cached, cfg.qk_rope_head_dim).to(dtype)
    if kind == 'dfly':
        context = DflyTargetKV(latent, rope, torch.rand(batch, width, cached) > 0.4)
        expected = naive_dfly(module, hidden, positions, context)
        name = 'DflyMLA'
    else:
        context = pack_mla_rows(tuple(MLADraftKVSlice(latent[r:r + 1], rope[r:r + 1], torch.arange(cached)[None],
                                       torch.ones(1, cached, dtype=torch.bool), torch.tensor([cached]))
                        for r in range(batch)))
        expected = per_row_attention(module, hidden, positions, context)
        name = 'DraftMLAAttention'
    actual = module(hidden, positions, context=context)
    check_parity(actual, expected, record_property, name)
    record_property(name + '_fp32_context_mean_abs_' + str(dtype),
                    (actual.float() - expected.float()).abs().mean().item())
    monkeypatch.setattr(mtp if kind == 'dfly' else common, 'absorbed_mla', rounded_context_mla)
    rounded = module(hidden, positions, context=context)
    check_parity(rounded, expected, record_property, name + '_rounded_context')
    record_property(name + '_rounded_context_mean_abs_' + str(dtype),
                    (rounded.float() - expected.float()).abs().mean().item())


@pytest.mark.parametrize('kind', ['dfly', 'draft'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_large_head_geometry_parity(kind, dtype, record_property):
    torch.manual_seed(613)
    dimensions = dict(hidden_size=32, q_lora_rank=16, kv_lora_rank=512,
                      qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128)
    batch, width, cached = 1, 7, 64
    hidden = torch.randn(batch, width, 32).to(dtype)
    positions = torch.arange(cached, cached + width)[None]
    latent = torch.randn(batch, cached, 512).to(dtype)
    rope = torch.randn(batch, cached, 64).to(dtype)
    if kind == 'dfly':
        module = DflyMLA(replace(config_for('dfly'), num_attention_heads=128, **dimensions)).to(dtype)
        module.learnable_sink_param.copy_(torch.linspace(-4, 3.5, 128))
        context = DflyTargetKV(latent, rope, torch.rand(batch, width, cached) > 0.4)
        expected = naive_dfly(module, hidden, positions, context)
        name = 'DflyMLA'
    else:
        module = DraftMLAAttention(replace(tiny(attention_window=32), num_attention_heads=96, **dimensions),
                                   layout=DraftParallelLayout(8, 0), reduce=lambda x: x * 8).to(dtype)
        context = MLADraftKVSlice(latent, rope, torch.arange(cached)[None],
                                  torch.ones(1, cached, dtype=torch.bool), torch.tensor([cached]))
        expected = per_row_attention(module, hidden, positions, context)
        name = 'DraftMLAAttention'
    check_parity(module(hidden, positions, context=context), expected, record_property, name)
