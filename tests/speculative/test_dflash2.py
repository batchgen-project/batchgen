"""CPU correctness against independent equations and pinned released metadata.

Fixtures are config.json and the verbatim safetensors header from
RadixArk/Kimi-K3.1-Dflash2-Preview at ea257b38a8ee755b65287bb8ccd0938b519ce26b.
Only the 8-byte size and 9696-byte header were downloaded, not the weights.
"""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from batchgen.contracts.spec_algorithm import DraftParallelLayout
from batchgen.speculative.algorithms.common import DraftMLAAttention, Rotary
from batchgen.speculative.algorithms.dflash import (
    DFlash2Algorithm, DFlash2BlockDrafter, DFlash2CandidateSelector, DFlash2Config,
    DFlashGroupedConv, dflash2_checkpoint_shapes, load_dflash2_weights,
)
from batchgen.speculative.algorithms.draft_kv import MLADraftKVCacheStore
from batchgen.speculative.composition import create_spec_algorithm
from batchgen.speculative.serving import resolve_serving_spec_settings

FIXTURES = Path(__file__).parent / 'fixtures'


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('GPU execution forbidden')
    monkeypatch.setattr(torch.cuda, '_lazy_init', forbidden)
    monkeypatch.setattr(torch.cuda, 'synchronize', forbidden)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tiny(**kwargs):
    return replace(DFlash2Config(), hidden_size=16, intermediate_size=32,
                   num_attention_heads=8, num_layers=2, hidden_state_layers=(0, 1, 2),
                   q_lora_rank=8, kv_lora_rank=4, qk_nope_head_dim=4,
                   qk_rope_head_dim=4, v_head_dim=4, conv_group_size=4,
                   selector_rank=4, vocab_size=40, draft_vocab_size=40,
                   mask_token_id=39, **kwargs)


def settings(tmp_path, values=None, depth=4):
    values = json.loads((FIXTURES / 'kimi_dflash2_config.json').read_text()) if values is None else values
    (tmp_path / 'config.json').write_text(json.dumps(values))
    save_file({}, str(tmp_path / 'model.safetensors'))
    return resolve_serving_spec_settings(model_name='moonshotai/Kimi-K3.1-Pro', algorithm='dflash',
                                         draft_path=str(tmp_path), num_tokens=depth)


def independent_state(cfg, dtype=torch.float32):
    """Build the exported schema from dimensions, without module.state_dict()."""
    h, i, q, r, p, n, v = (cfg.hidden_size, cfg.intermediate_size, cfg.q_lora_rank,
                           cfg.kv_lora_rank, cfg.qk_rope_head_dim, cfg.qk_nope_head_dim, cfg.v_head_dim)
    shapes = {'fc.weight': (h, h * len(cfg.hidden_state_layers)), 'hidden_norm.weight': (h,),
              'norm.weight': (h,), 'candidate_selector.hidden_projection.weight': (cfg.selector_rank, h),
              'candidate_selector.predecessor_codebook': (cfg.vocab_size, cfg.selector_rank),
              'candidate_selector.successor_codebook': (cfg.vocab_size, cfg.selector_rank)}
    for layer in range(cfg.num_layers):
        prefix = f'layers.{layer}.'
        local = {'input_layernorm.weight': (h,), 'post_attention_layernorm.weight': (h,),
                 'self_attn.q_a_proj.weight': (q, h), 'self_attn.q_a_layernorm.weight': (q,),
                 'self_attn.q_b_proj.weight': (cfg.num_attention_heads * (n + p), q),
                 'self_attn.kv_a_proj_with_mqa.weight': (r + p, h), 'self_attn.kv_a_layernorm.weight': (r,),
                 'self_attn.kv_b_proj.weight': (cfg.num_attention_heads * (n + v), r),
                 'self_attn.o_proj.weight': (h, cfg.num_attention_heads * v),
                 'mlp.gate_proj.weight': (i, h), 'mlp.up_proj.weight': (i, h), 'mlp.down_proj.weight': (h, i)}
        for branch in ('attention_conv', 'mlp_conv'):
            local[branch + '.base_kernel'] = (2, cfg.conv_kernel_size, h)
            local[branch + '.kernel_projection.weight'] = (2 * cfg.conv_kernel_size * h // cfg.conv_group_size, h)
        shapes.update({prefix + key: shape for key, shape in local.items()})
    return {key: (torch.randn(shape) * 0.15).to(dtype) for key, shape in shapes.items()}


def test_exact_released_config_and_all_86_header_tensors(tmp_path):
    result = settings(tmp_path)
    cfg = result.config
    assert isinstance(cfg, DFlash2Config)
    assert cfg.block_size == 5 and cfg.num_layers == 5
    assert cfg.attention_mode == 'mla' and cfg.attention_window == 1024
    assert cfg.capture_spec == result.capture_spec
    assert cfg.capture_spec.points == tuple((i, 'attn_res', n) for n, i in enumerate((7, 23, 51, 67, 83, 91)))
    assert cfg.capture_spec.hidden_width == 7168
    assert '535833b1b6099ea85659e047561ed0f22ab38db1' in cfg.capture_spec.provenance
    assert (cfg.rope_theta, cfg.rope_scaling_factor, cfg.rope_original_context) == (50000, 32, 32768)
    header = json.loads((FIXTURES / 'kimi_dflash2_header.json').read_text())
    header.pop('__metadata__')
    expected = {key: tuple(value['shape']) for key, value in header.items()}
    assert len(expected) == 86
    assert dflash2_checkpoint_shapes(cfg) == expected
    assert {value['dtype'] for value in header.values()} == {'BF16'}
    assert sum(math.prod(shape) for shape in expected.values()) == 2784811008
    assert max(value['data_offsets'][1] for value in header.values()) == 5569622016
    for depth in range(1, 5):
        assert settings(tmp_path, depth=depth).num_tokens == depth
    with pytest.raises(ValueError, match='exceeds checkpoint'):
        settings(tmp_path, depth=5)


@pytest.mark.parametrize('architectures', [None, [], ['UnknownDFlash'], ['DFlash2DraftModel', 'DFlashDraftModel']])
def test_exact_architecture_dispatch_fails_closed(tmp_path, architectures):
    values = json.loads((FIXTURES / 'kimi_dflash2_config.json').read_text())
    values['architectures'] = architectures
    with pytest.raises(ValueError, match='architectures'):
        settings(tmp_path, values)


def test_config_dispatch_and_strict_weight_loading(tmp_path):
    cfg = tiny()
    assert isinstance(create_spec_algorithm('dflash', cfg=cfg), DFlash2Algorithm)
    assert isinstance(create_spec_algorithm('dflash', cfg=asdict(cfg)), DFlash2Algorithm)
    state = independent_state(cfg)
    head = DFlash2BlockDrafter(cfg)
    load_dflash2_weights(head, state=state)
    save_file(state, str(tmp_path / 'model.safetensors'))
    load_dflash2_weights(head, path=tmp_path)
    for key, value in state.items():
        torch.testing.assert_close(head.state_dict()[key], value, rtol=0, atol=0)
    variants = [dict(state, unexpected=torch.zeros(1)),
                {key: value for key, value in state.items() if key != 'norm.weight'},
                dict(state, **{'norm.weight': torch.zeros(1)}),
                dict(state, **{'norm.weight': state['norm.weight'].bfloat16()})]
    for bad in variants:
        before = head.norm.weight.clone()
        with pytest.raises(ValueError, match='checkpoint'):
            load_dflash2_weights(head, state=bad)
        assert torch.equal(head.norm.weight, before)


def reference_rope(x, positions, cfg):
    dim = cfg.qk_rope_head_dim
    low = max(math.floor(dim * math.log(cfg.rope_original_context / (cfg.rope_beta_fast * 2 * math.pi)) / (2 * math.log(cfg.rope_theta))), 0)
    high = min(math.ceil(dim * math.log(cfg.rope_original_context / (cfg.rope_beta_slow * 2 * math.pi)) / (2 * math.log(cfg.rope_theta))), dim - 1)
    high = high + 0.001 if high == low else high
    indices = torch.arange(dim // 2, dtype=torch.float32)
    ramp = ((indices - low) / (high - low)).clamp(0, 1)
    powers = cfg.rope_theta ** (2 * indices / dim)
    extrapolation = 1 - ramp
    freq = (1 / (cfg.rope_scaling_factor * powers)) * (1 - extrapolation) + (1 / powers) * extrapolation
    def scale(mult):
        return 1 if cfg.rope_scaling_factor <= 1 else 1 + 0.1 * mult * math.log(cfg.rope_scaling_factor)
    amplitude = scale(cfg.rope_mscale) / scale(cfg.rope_mscale_all_dim)
    angle = positions[..., None, None].float() * freq
    pairs = x.float().reshape(*x.shape[:-1], -1, 2)
    c, s = angle.cos() * amplitude, angle.sin() * amplitude
    return torch.stack((pairs[..., 0] * c - pairs[..., 1] * s,
                        pairs[..., 1] * c + pairs[..., 0] * s), -1).flatten(-2).to(x.dtype)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('all_dim', [0.0, 1.0])
def test_interleaved_64_dim_deepseek_yarn(dtype, all_dim):
    cfg = replace(tiny(), qk_rope_head_dim=64, rope_mscale_all_dim=all_dim)
    rotary = Rotary(64, cfg.rope_theta, 32, interleaved=True, rope_type='yarn',
                    original_context=cfg.rope_original_context, mscale=1, mscale_all_dim=all_dim).to(dtype)
    x = torch.randn(2, 4, 3, 64).to(dtype)
    positions = torch.tensor([[0, 32768, 131072, 1048575], [5, 8192, 35000, 700000]])
    torch.testing.assert_close(rotary(x, positions), reference_rope(x, positions, cfg), rtol=0, atol=0)


def norm(x, weight, eps):
    return (x.float() * (x.float().square().mean(-1, keepdim=True) + eps).rsqrt() * weight.float()).to(x.dtype)


def reference_mla(module, hidden, positions, rows, cfg):
    state = module.state_dict()
    linear = lambda x, name: F.linear(x, state[name + '.weight'])
    q = linear(norm(linear(hidden, 'q_a_proj'), state['q_a_layernorm.weight'], cfg.rms_norm_eps), 'q_b_proj')
    q = q.reshape(*hidden.shape[:2], cfg.num_attention_heads, cfg.qk_nope_head_dim + cfg.qk_rope_head_dim)
    q = torch.cat((q[..., :cfg.qk_nope_head_dim], reference_rope(q[..., cfg.qk_nope_head_dim:], positions, cfg)), -1)
    raw = linear(hidden, 'kv_a_proj_with_mqa')
    c = norm(raw[..., :cfg.kv_lora_rank], state['kv_a_layernorm.weight'], cfg.rms_norm_eps)
    kr = reference_rope(raw[..., cfg.kv_lora_rank:].unsqueeze(2), positions, cfg).squeeze(2)
    outputs = []
    scale = (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) ** -0.5
    scale *= (1 + 0.1 * cfg.rope_mscale_all_dim * math.log(cfg.rope_scaling_factor)) ** 2
    for r, row in enumerate(rows):
        latent = torch.cat((row.latent, c[r:r+1]), 1)
        key_rope = torch.cat((row.rope_key, kr[r:r+1]), 1)
        kv = linear(latent, 'kv_b_proj').reshape(1, -1, cfg.num_attention_heads, cfg.qk_nope_head_dim + cfg.v_head_dim)
        key = torch.cat((kv[..., :cfg.qk_nope_head_dim], key_rope.unsqueeze(2).expand(-1, -1, cfg.num_attention_heads, -1)), -1)
        value = kv[..., cfg.qk_nope_head_dim:]
        kp = torch.cat((row.positions, positions[r:r+1]), 1)
        valid = torch.cat((row.mask, torch.ones_like(positions[r:r+1], dtype=torch.bool)), 1)
        mask = valid[:, None] & (kp[:, None] <= positions[r:r+1, :, None]) & (kp[:, None] > positions[r:r+1, :, None] - cfg.attention_window)
        scores = torch.einsum('bqhd,bkhd->bhqk', q[r:r+1].float(), key.float()) * scale
        probs = scores.masked_fill(~mask[:, None], -torch.inf).softmax(-1)
        outputs.append(torch.einsum('bhqk,bkhd->bqhd', probs, value.float()).to(hidden.dtype).flatten(-2))
    return linear(torch.cat(outputs), 'o_proj')


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_mla_full_qk_width_window_and_causal_parity(dtype):
    torch.manual_seed(93)
    cfg = replace(tiny(attention_window=8), qk_rope_head_dim=64, qk_nope_head_dim=128, v_head_dim=128)
    attn = DraftMLAAttention(cfg, layout=DraftParallelLayout(1, 0)).to(dtype)
    cache = MLADraftKVCacheStore(8, rollback_tokens=5)
    cache.allocate((4, 2), 1, cfg.kv_lora_rank, 64, dtype, 'cpu')
    context = torch.randn(2, 11, cfg.hidden_size).to(dtype)
    pos = torch.arange(11).expand(2, -1)
    c, kr = attn.project_kv(context, pos)
    cache.append((4, 2), 0, c, kr, positions=pos)
    x = torch.randn(2, 5, cfg.hidden_size).to(dtype)
    positions = torch.arange(11, 16).expand(2, -1)
    rows = cache.slice_rows((4, 2))
    wanted = reference_mla(attn, x, positions, rows, cfg)
    actual = attn(x, positions, context=rows)
    torch.testing.assert_close(actual, wanted, rtol=3e-5 if dtype == torch.float32 else 0.01,
                               atol=2e-6 if dtype == torch.float32 else 0.005)
    changed = x.clone(); changed[:, -1] += 4
    torch.testing.assert_close(attn(changed, positions, context=rows)[:, :-1], actual[:, :-1], rtol=0, atol=0)
    assert attn.softmax_scale == pytest.approx(192 ** -0.5 * (1 + 0.1 * math.log(32)) ** 2)


def sorted_visible(row):
    order = row.positions[0].argsort()
    valid = row.mask[0, order]
    return row.positions[0, order][valid], row.latent[0, order][valid]


def test_1024_window_absolute_positions_rollback_eviction_and_exact_bytes():
    cache = MLADraftKVCacheStore(1024, rollback_tokens=5)
    cache.reserve(2, 5, 512, 64, torch.bfloat16, 'cpu')
    assert cache.bytes_per_token == 5 * 576 * 2
    assert cache.bytes_per_sequence == 1029 * 5 * 576 * 2 + 5 * 2 * 8 + 2 * 8
    assert cache.reserved_bytes == 2 * cache.bytes_per_sequence + 1029 * 8
    reserved = cache.reserved_bytes
    cache.prepare_rows({11: 1048576, 3: 90}, token_budget=1)
    cache.allocate((11, 3), 5, 512, 64, torch.bfloat16, 'cpu')
    values = torch.arange(1030).view(1, -1, 1).expand(2, -1, 512).to(torch.bfloat16)
    rope = torch.ones(2, 1030, 64, dtype=torch.bfloat16)
    for layer in range(5):
        cache.append((11, 3), layer, values, rope, counts=torch.tensor([1030, 90]),
                     positions=torch.arange(1030).expand(2, -1))
    for sid, length in ((11, 1030), (3, 90)):
        pos, latent = sorted_visible(cache.slice_rows((sid,))[0])
        assert torch.equal(pos, torch.arange(max(0, length - 1024), length))
        assert torch.equal(latent[:, 0], pos.bfloat16())
    for layer in range(5):
        positions = torch.tensor([1030, 90])[:, None] + torch.arange(3)
        cache.append((11, 3), layer, positions[:, :, None].expand(-1, -1, 512).bfloat16(), rope[:, :3], positions=positions)
    cache.rollback((11, 3), torch.tensor([1030, 91]))
    pos, latent = sorted_visible(cache.slice_rows((11,))[0])
    assert torch.equal(pos, torch.arange(6, 1030))
    assert torch.equal(latent[:, 0], pos.bfloat16())
    before = cache.lengths((11, 3)).clone()
    with pytest.raises(RuntimeError, match='retained complete window'):
        cache.rollback((11, 3), torch.tensor([1024, 91]))
    assert torch.equal(cache.lengths((11, 3)), before)
    assert cache.reserved_bytes == reserved
    cache.evict((11, 3))
    assert cache.reserved_bytes == reserved
    cache.prepare_rows({99: 12})
    cache.allocate((99,), 5, 512, 64, torch.bfloat16, 'cpu')
    assert cache.lengths((99,)).tolist() == [0]
    assert not cache.slice_rows((99,))[0].mask.any()


def reference_conv(hidden, coefficients, base, group_size):
    output = torch.zeros_like(hidden)
    for row in range(hidden.shape[0]):
        for pos in range(hidden.shape[1]):
            for channel in range(hidden.shape[2]):
                group = channel // group_size
                for tap in range(min(base.shape[0], pos + 1)):
                    output[row, pos, channel] += (base[tap, channel] + coefficients[row, pos, tap, group]) * hidden[row, pos-tap, channel]
    return output


def test_grouped_conv_both_sides_and_block_boundaries():
    torch.manual_seed(812)
    conv = DFlashGroupedConv(16, 5, 2, 4)
    with torch.no_grad():
        conv.base_kernel.normal_()
    x = torch.randn(3, 5, 16)
    coefficients = F.linear(x, conv.kernel_projection.weight).reshape(3, 5, 2, 2, 4)
    branch, finish = conv.prepare(x)
    torch.testing.assert_close(branch, reference_conv(x, coefficients[:, :, 0], conv.base_kernel[0], 4))
    y = torch.randn_like(x)
    torch.testing.assert_close(conv.finish(y, finish), reference_conv(y, coefficients[:, :, 1], conv.base_kernel[1], 4))
    changed = x.clone(); changed[0, -1] += 100
    torch.testing.assert_close(conv.prepare(changed)[0][1:], branch[1:], rtol=0, atol=0)


@pytest.mark.parametrize('greedy', [False, True])
def test_top32_conditional_selector_returns_true_proposal_distributions(greedy):
    torch.manual_seed(387)
    cfg = tiny()
    selector = DFlash2CandidateSelector(cfg)
    with torch.no_grad():
        selector.predecessor_codebook.normal_(std=0.6)
        selector.successor_codebook.normal_(std=0.6)
    hidden, logits = torch.randn(2, 4, 16), torch.randn(2, 4, 40)
    anchors = torch.tensor([2, 9])
    temperatures = torch.tensor([0.7, 1.3])
    uniform = lambda shape, **kw: torch.full(shape, 0.42)
    tokens, q = selector(hidden, logits, anchors, temperature=temperatures,
                         uniform=uniform, greedy=torch.full((2,), greedy))
    unary, candidates = logits.topk(32, dim=-1)
    projected = F.linear(hidden, selector.hidden_projection.weight)
    previous = anchors
    for step in range(4):
        for row in range(2):
            scores = torch.stack([unary[row, step, k] + sum(
                selector.predecessor_codebook[previous[row], r] * projected[row, step, r] *
                selector.successor_codebook[token, r] for r in range(4)) for k, token in enumerate(candidates[row, step])])
            probs = (scores / temperatures[row]).softmax(-1)
            chosen = scores.argmax() if greedy else (probs.cumsum(-1) <= 0.42).sum().clamp_max(31)
            if greedy:
                probs = F.one_hot(chosen, 32).float()
            expected = torch.zeros(40).scatter(-1, candidates[row, step], probs)
            torch.testing.assert_close(q[row, step], expected, rtol=1e-5, atol=1e-6)
            assert tokens[row, step] == candidates[row, step, chosen]
        previous = tokens[:, step]
    torch.testing.assert_close(q.sum(-1), torch.ones(2, 4))
    assert (q.count_nonzero(-1) == (1 if greedy else 32)).all()


def test_tp8_shards_and_reductions_equal_full_attention_and_mlp():
    torch.manual_seed(521)
    cfg = tiny(attention_window=8)
    state = independent_state(cfg)
    full = DFlash2BlockDrafter(cfg)
    load_dflash2_weights(full, state=state)
    ranks = [DFlash2BlockDrafter(cfg, layout=DraftParallelLayout(8, rank), reduce=lambda x: x) for rank in range(8)]
    for head in ranks:
        load_dflash2_weights(head, state=state)
        assert head.layers[0].self_attn.num_heads == 1
        assert head.layers[0].self_attn.q_a_proj.weight.shape == (8, 16)
        assert head.layers[0].self_attn.kv_a_proj_with_mqa.weight.shape == (8, 16)
        assert head.layers[0].self_attn.q_b_proj.weight.shape == (8, 8)
        assert head.layers[0].mlp.gate_proj.weight.shape == (4, 16)
        assert torch.equal(head.candidate_selector.predecessor_codebook, state['candidate_selector.predecessor_codebook'])
    cache = MLADraftKVCacheStore(8)
    cache.allocate((1,), 2, 4, 4, torch.float32, 'cpu')
    taps = {i: torch.randn(1, 3, 16) for i in cfg.hidden_state_layers}
    full.condition(taps, torch.arange(3)[None], cache, (1,), torch.tensor([3]))
    hidden = torch.randn(1, 5, 16)
    positions = torch.arange(3, 8)[None]
    for index, layer in enumerate(full.layers):
        context = cache.slice_rows((1,), index)
        expected = layer(hidden, positions, context)
        branch, coefficients = layer.attention_conv.prepare(layer.input_layernorm(hidden))
        outputs = [head.layers[index].self_attn(branch, positions, context=context) for head in ranks]
        summed = hidden + layer.attention_conv.finish(sum(outputs), coefficients)
        branch, coefficients = layer.mlp_conv.prepare(layer.post_attention_layernorm(summed))
        summed = summed + layer.mlp_conv.finish(sum(head.layers[index].mlp(branch) for head in ranks), coefficients)
        torch.testing.assert_close(summed, expected, rtol=3e-5, atol=2e-6)
        hidden = summed
    with pytest.raises(ValueError, match='unimplemented draft layout'):
        DraftParallelLayout(4, 0)


@pytest.mark.parametrize('k', range(5))
def test_algorithm_all_depths_commit_only_accepted_target_context(k):
    cfg = tiny(attention_window=8)
    algorithm = DFlash2Algorithm(cfg)
    embedding = torch.randn(40, 16)
    lm_head = torch.randn(40, 16)
    calls = []
    def head(hidden):
        calls.append(hidden.shape)
        return F.linear(hidden, lm_head)
    engine = NS(model_name='kimi-k3.1-pro', has_linear_attention_state=True,
                supports_kda_spec_rollback=True, device='cpu', dtype=torch.float32,
                target_embed_tokens=lambda ids: F.embedding(ids, embedding), target_lm_head=head,
                draft_parallel_layout=DraftParallelLayout(1, 0))
    algorithm.load(engine, cfg={'state_dict': independent_state(cfg)})
    state = NS(batch_key=(3, 8), row_epochs=(1, 1), cache_seqlens=torch.tensor([7, 3]), last_tokens=torch.tensor([4, 5]))
    view = NS(state=state, draft_k=k)
    taps = {i: torch.randn(2, 7, 16) for i in cfg.hidden_state_layers}
    algorithm.on_prefill(view, taps, state.last_tokens)
    assert algorithm.cache.lengths((3, 8)).tolist() == [7, 3]
    proposal = algorithm.propose(view, taps, state.last_tokens)
    assert proposal.tokens.shape == (2, k)
    assert algorithm.cache.lengths((3, 8)).tolist() == [7, 3]
    counts = torch.tensor([k + 1, 0])
    verified = {i: torch.randn(2, k + 1, 16) for i in cfg.hidden_state_layers}
    algorithm.on_commit(view, NS(counts=counts), NS(hidden_taps=verified))
    assert algorithm.cache.lengths((3, 8)).tolist() == [8 + k, 3]
    fused = algorithm.head.hidden_norm(algorithm.head.fc(torch.cat(list(verified.values()), -1)))
    expected, _ = algorithm.head.layers[0].self_attn.project_kv(fused, state.cache_seqlens[:, None] + torch.arange(k + 1))
    row = algorithm.cache.slice_rows((3,))[0]
    for offset in range(k + 1):
        physical = (row.positions[0] == 7 + offset).nonzero().squeeze()
        torch.testing.assert_close(row.latent[0, physical], expected[0, offset])
    assert len(calls) == int(k > 0)
    if k:
        assert calls[0] == (10, 1, 16)
    algorithm.on_sequences_evicted((3, 8))
    assert algorithm.stats()['active_sequences'] == 0
