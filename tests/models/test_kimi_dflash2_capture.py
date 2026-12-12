"""CPU-only semantic captures: eager, carried prefill, graph bodies and retention."""
from dataclasses import replace
from types import SimpleNamespace as NS, MethodType

import pytest
import torch

from tests.models import test_kimi_k31_spec_and_kda_rollback as seam
from batchgen.contracts.spec_algorithm import CaptureSpec, CapturedHiddenStates, SpecDraftPlan
from batchgen.models.moonshotai.kimi_linear.layer_body import capture_kimi_hidden
from batchgen.models.moonshotai.kimi_linear.block_residual import (
    BlockResidualCarrier, decoder_layer_forward_block_residual,
)
from batchgen.models.spec_verify_contexts import capture_prefill_hidden
from batchgen.speculative.composition import TargetVerifyAdapter
from batchgen.worker.spec_tap_store import SpecHiddenTapStore


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('GPU execution forbidden')
    monkeypatch.setattr(torch.cuda, '_lazy_init', forbidden)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    BlockResidualCarrier.reset()
    torch.set_num_threads(previous)


def capture_spec(layers=(0, 1, 2, 3)):
    return CaptureSpec(layers, 'attn_res', 8, 'test-kimi-dflash2')


def independent_mix(hidden, bank, next_layer):
    values = torch.cat((bank, hidden.reshape(-1, 8)[:, None]), 1).float()
    rms = (values.square().mean(-1) + next_layer.self_attention_res_norm.variance_epsilon).rsqrt()
    weight = next_layer.self_attention_res_norm.weight.float() * next_layer.self_attention_res_proj.weight[0].float()
    scores = (values * weight).sum(-1) * rms
    return (scores.softmax(-1)[..., None] * values).sum(1).reshape_as(hidden).to(hidden.dtype)


def test_readonly_mixer_matches_next_attention_input_without_bank_mutation():
    model = seam.tiny_model(5)
    hidden, bank = torch.randn(2, 4, 8), torch.randn(8, 2, 8)
    before, old_hidden, version = bank.clone(), hidden.clone(), bank._version
    layer = model.model.layers[2]  # A boundary: capture must not append/reset it.
    out = capture_kimi_hidden(hidden, bank, next_layer=layer, stream_kind='attn_res')
    torch.testing.assert_close(out, independent_mix(hidden, bank, layer), rtol=1e-5, atol=2e-6)
    assert torch.equal(bank, before) and bank._version == version
    assert torch.equal(hidden, old_hidden)
    assert not torch._C._overlaps(out, hidden) and not torch._C._overlaps(out, bank)
    with pytest.raises(ValueError, match='independent storage'):
        capture_kimi_hidden(hidden, bank, next_layer=layer, stream_kind='attn_res', buffer=hidden)
    with pytest.raises(ValueError, match='independent storage'):
        capture_kimi_hidden(hidden, bank, next_layer=layer, stream_kind='attn_res', buffer=bank[:, 0].reshape_as(hidden))


@pytest.mark.parametrize('carried', [False, True])
def test_prefill_eager_and_carried_streams_match_without_mutation(carried):
    model = seam.tiny_model(5)
    seam.install_layer_math(model)
    spec = capture_spec()
    ids = torch.tensor([[1, 2, 3, 4]])
    seen = {}
    def observe(layer, args, output):
        hidden, bank = output
        if layer.layer_idx in spec.target_layer_ids:
            before, version = bank.clone(), bank._version
            seen[layer.layer_idx] = independent_mix(hidden, bank, model.model.layers[layer.layer_idx + 1])
            actual = capture_kimi_hidden(hidden, bank, next_layer=model.model.layers[layer.layer_idx + 1], stream_kind='attn_res')
            assert torch.equal(bank, before) and bank._version == version
            torch.testing.assert_close(actual, seen[layer.layer_idx], rtol=1e-5, atol=2e-6)
    handles = [layer.register_forward_hook(observe) for layer in model.model.layers]
    with torch.no_grad():
        plain = model.model(input_ids=ids)
        expected, eager = model.model(input_ids=ids, capture_spec=spec)
        torch.testing.assert_close(plain, expected, rtol=0, atol=0)
        if carried:
            BlockResidualCarrier.configure(5, 2)
            for layer in model.model.layers:
                layer.forward = MethodType(decoder_layer_forward_block_residual, layer)
        with capture_prefill_hidden(model, spec) as prefill:
            if carried:
                hidden = model.model.embed_tokens(ids)
                for layer in model.model.layers:
                    hidden = layer(hidden)[0]
            else:
                model.model(input_ids=ids)
    assert eager.capture_spec == prefill.capture_spec == spec
    for layer in spec.target_layer_ids:
        torch.testing.assert_close(prefill[layer], eager[layer], rtol=0, atol=0)
        torch.testing.assert_close(prefill[layer], seen[layer], rtol=1e-5, atol=2e-6)
    for handle in handles:
        handle.remove()
    with pytest.raises(ValueError, match='following decoder'):
        model.model(input_ids=ids, capture_spec=capture_spec((4,)))


def test_whole_model_graph_body_attn_res_matches_eager_for_both_ffn_paths(monkeypatch):
    model = seam.tiny_model(5)
    seam.install_layer_math(model)
    bucket, bank = 3, torch.zeros(3, 3, 8)
    spec = capture_spec()
    segments, moes = [], {}
    for i, layer in enumerate(model.model.layers):
        fold = i % 2 == 0
        def forward(x, *, mla_schedule, kda_cu_seqlens, layer=layer, fold=fold):
            def append(prefix, active):
                bank[:, active.shape[1]].copy_(prefix)
                return bank[:, :active.shape[1] + 1]
            result = seam.run_kimi_block_residual_layer_body(
                layer=layer, hidden_states=x, block_residual=bank[:, :(layer.layer_idx + 1) // 2],
                ops=seam.KimiLayerBodyOps(attn=lambda h: (layer._run_attn(h), {}),
                                         ffn=layer._run_ffn if fold else None, append_boundary=append))
            result.pop('block_residual')
            return result
        segments.append(NS(is_kda=layer.is_linear_attn, fold_ffn=fold, forward=forward))
        if not fold:
            moes[i] = NS(forward=lambda *, padded, local, num_valid_tokens, layer=layer: {'moe_output': layer._run_ffn(padded)})
    graph = seam.KimiK3WholeModelSegment(model=model, layer_segments=segments, moe_segments=moes,
        statics={bucket: NS(block_residual=bank)}, tp_size=1, tp_rank=0, device=torch.device('cpu'),
        hidden_size=8, dtype=torch.float32, max_bucket_size=bucket, capture_spec=spec)
    monkeypatch.setattr(graph, '_get_mla_schedule', lambda bucket: None)
    graph.setup_static_buffers(bucket)
    ids = torch.tensor([[1], [2], [3]])
    with torch.no_grad():
        eager, captures = model.model(input_ids=ids, capture_spec=spec)
        result = graph.forward(input_ids=ids, num_valid_tokens=torch.tensor([3], dtype=torch.int32))
    torch.testing.assert_close(result['hidden_states'], eager, rtol=0, atol=0)
    for layer in spec.target_layer_ids:
        torch.testing.assert_close(result[f'hidden_layer_{layer}'], captures[layer], rtol=0, atol=0)
        assert result[f'hidden_layer_{layer}'].data_ptr() == graph._capture_buffers[bucket][layer].data_ptr()
    before, version = bank.clone(), bank._version
    graph._capture_hidden(torch.randn(3, 1, 8), bucket, 1)
    assert bank._version == version and torch.equal(bank, before)


def test_capture_identity_survives_host_restore_staging_retirement_and_prefix():
    spec = capture_spec((0, 2))
    store = SpecHiddenTapStore(capture_spec=spec)
    def taps(width, batch=False, bound=spec):
        return CapturedHiddenStates({i: torch.randn(*((1,) if batch else ()), width, 8) for i in spec.target_layer_ids}, capture_spec=bound)
    original = taps(3)
    store.capture('seq', original, torch.tensor([1, 2, 3]), 4)
    restored, ids = store.restore(('seq',), device='cpu')
    assert restored.capture_spec == spec
    assert store.entries['seq'].capture_spec == spec
    for layer in spec.target_layer_ids:
        assert torch.equal(restored[layer][0], original[layer])
    store.reserve_staging(max_rows=1, max_width=5, tap_shapes={i: ((8,), torch.float32) for i in spec.target_layer_ids}, selection_widths={}, pin_memory=False)
    verified = taps(5, batch=True)
    staged = store.stage(verified, torch.tensor([[4, 5, 6, 7, 8]]))
    store.retire(('seq',), staged, [[5, 6, 7]], [3])
    assert store.entries['seq'].input_ids.tolist() == [1, 2, 3, 4, 5, 6]
    assert store.entries['seq'].last_token == 7
    store.on_sequences_evicted(('seq',))
    assert store.restore(('seq',), device='cpu')[0].capture_spec == spec
    store.on_sequences_finished(('seq',))
    assert store.seed_prefix('resumed', [1, 2, 3, 4, 5, 6, 7]) == 6
    assert store.entries['resumed'].capture_spec == spec
    for bad in (replace(spec, stream_kind='post_layer_partial_sum'), replace(spec, hidden_width=16),
                replace(spec, target_layer_ids=(2, 0)), replace(spec, provenance='different-checkpoint')):
        with pytest.raises(ValueError, match='spec mismatch'):
            store.stage(taps(5, batch=True, bound=bad), torch.tensor([[4, 5, 6, 7, 8]]))
        store.entries['resumed'].capture_spec = bad
        with pytest.raises(ValueError, match='spec mismatch'):
            store.restore(('resumed',), device='cpu')
        store.entries['resumed'].capture_spec = spec
    with pytest.raises(ValueError, match='spec mismatch'):
        store.capture('bad', dict(original), torch.tensor([1, 2, 3]), 4)


def test_verify_adapter_passes_semantic_spec_and_refuses_mismatched_stream():
    spec = capture_spec((0, 2))
    view = NS(state=NS(last_tokens=torch.tensor([1])))
    proposal = SpecDraftPlan(4, torch.tensor([[2, 3, 4, 5]]))
    seen = []
    def verify(**kw):
        seen.append(kw)
        return torch.zeros(1, 5, 40), CapturedHiddenStates({i: torch.ones(1, 5, 8) for i in spec.target_layer_ids}, capture_spec=spec)
    adapter = TargetVerifyAdapter(verify=verify, metadata=lambda *a: {}, capture_spec=spec)
    result = adapter(view, proposal)
    assert seen[0]['capture_spec'] == spec and seen[0]['capture_layer_indices'] == (0, 2)
    assert result.hidden_taps.capture_spec == spec
    adapter.verify = lambda **kw: (torch.zeros(1, 5, 40), dict(result.hidden_taps))
    with pytest.raises(ValueError, match='semantic contract'):
        adapter(view, proposal)
