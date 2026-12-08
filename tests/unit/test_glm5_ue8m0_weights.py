"""CPU load-time numerical and parameter-server publication contracts."""
import logging
from types import SimpleNamespace

import pytest
import torch

from batchgen.models.glm.glm5.weight_ue8m0 import (
    prepare_parameter_server_weights, requantize_fp8_weights_,
)
from batchgen_kernels.ue8m0 import validate_ue8m0_scales


@pytest.fixture(autouse=True)
def no_cuda(monkeypatch):
    def refuse(*a, **kw):
        raise AssertionError('CPU-only test initialized CUDA')
    monkeypatch.setattr(torch.cuda, '_lazy_init', refuse)


def pair(prefix, scale=0.7, shape=(129, 257)):
    g = torch.Generator().manual_seed(17)
    weight = (torch.randn(shape, generator=g) * 80).clamp(-448, 448).to(torch.float8_e4m3fn)
    scales = torch.full(tuple((d + 127) // 128 for d in shape), scale)
    return {prefix + '.weight': weight, prefix + '.weight_scale_inv': scales}


def dequant(state, prefix):
    scale = state[prefix + '.weight_scale_inv'].repeat_interleave(128, 0).repeat_interleave(128, 1)
    w = state[prefix + '.weight'].float()
    return w * scale[:w.shape[0], :w.shape[1]]


@pytest.mark.parametrize('layer', [0, 3, 78])
@pytest.mark.parametrize('projection', [
    'self_attn.q_a_proj', 'self_attn.q_b_proj', 'self_attn.kv_a_proj_with_mqa',
    'self_attn.kv_b_proj', 'self_attn.o_proj', 'self_attn.indexer.wk',
    'self_attn.indexer.wq_b', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj',
    'mlp.experts.0.gate_proj', 'mlp.experts.0.up_proj', 'mlp.experts.0.down_proj',
    'mlp.shared_experts.gate_proj', 'mlp.shared_experts.up_proj', 'mlp.shared_experts.down_proj',
])
def test_all_target_and_mtp_weight_pairs_are_requantized(layer, projection, caplog):
    prefix = f'model.layers.{layer}.{projection}'
    state = pair(prefix)
    before = dequant(state, prefix)
    weight, scale = state[prefix+'.weight'], state[prefix+'.weight_scale_inv']
    original = weight.clone().float()
    with caplog.at_level(logging.INFO):
        count, error = requantize_fp8_weights_(state, arch_major=10)
    assert count == 1
    assert state[prefix+'.weight'] is weight and state[prefix+'.weight_scale_inv'] is scale
    validate_ue8m0_scales(scale, 'weight')
    assert torch.equal(weight.float(), (original * 0.7).clamp(-448, 448).to(torch.float8_e4m3fn).float())
    actual = (dequant(state, prefix) - before).abs()
    assert error == float(actual.max())
    assert torch.all(actual <= before.abs() / 16 + 2**-10)
    assert len(caplog.records) == 1
    assert 'converted_tensors=1 max_abs_error=' in caplog.text
    # A second preparation must be an exact no-op.
    saved = weight.view(torch.uint8).clone()
    assert requantize_fp8_weights_(state, arch_major=10) == (0, 0.0)
    assert torch.equal(saved, weight.view(torch.uint8))


@pytest.mark.parametrize('arch,scale', [(9, 0.7), (9, 0.5), (10, 0.5)])
def test_hopper_and_already_ue8m0_preserve_all_bytes(arch, scale):
    state = pair('x', scale)
    saved = {k: v.view(torch.uint8).clone() for k, v in state.items()}
    assert requantize_fp8_weights_(state, arch_major=arch) == (0, 0.0)
    for k, v in state.items():
        assert torch.equal(v.view(torch.uint8), saved[k])


def test_zero_scale_and_tiny_scale_keep_zero_payload_finite():
    state = pair('x', 0.0)
    requantize_fp8_weights_(state, arch_major=10)
    assert torch.count_nonzero(dequant(state, 'x')) == 0
    validate_ue8m0_scales(state['x.weight_scale_inv'], 'zero')


@pytest.mark.parametrize('scale', [-0.1, float('inf'), float('nan')])
def test_invalid_checkpoint_scales_fail_before_mutation(scale):
    state = pair('x', scale)
    saved = state['x.weight'].view(torch.uint8).clone()
    with pytest.raises(RuntimeError):
        requantize_fp8_weights_(state, arch_major=10)
    assert torch.equal(state['x.weight'].view(torch.uint8), saved)


def test_missing_scales_and_wrong_geometry_fail():
    state = pair('x')
    del state['x.weight_scale_inv']
    with pytest.raises(ValueError, match='missing'):
        requantize_fp8_weights_(state, arch_major=10)
    state['x.weight_scale_inv'] = torch.ones(1)
    with pytest.raises(ValueError, match='geometry'):
        requantize_fp8_weights_(state, arch_major=10)


def test_server_prepares_streamed_skeleton_and_mtp_aliases_once():
    streamed = pair('model.layers.0.self_attn.q_a_proj')
    skeleton = pair('model.layers.78.self_attn.indexer.wk')
    # Scales often live in skeleton even when the payload is streamed.
    skeleton['model.layers.0.self_attn.q_a_proj.weight_scale_inv'] = streamed.pop(
        'model.layers.0.self_attn.q_a_proj.weight_scale_inv')
    server = SimpleNamespace(get_skeleton_state_dict=lambda: dict(skeleton),
                             get_fp8_state_dict=lambda mapping: dict(streamed))
    assert prepare_parameter_server_weights(server, {}, arch_major=10)[0] == 2
    for name, tensor in skeleton.items():
        if name.endswith('weight_scale_inv'):
            validate_ue8m0_scales(tensor, name)
    # Hopper must not even request the new native alias API.
    assert prepare_parameter_server_weights(object(), {}, arch_major=9) == (0, 0.0)
    with pytest.raises(RuntimeError, match='rebuild'):
        prepare_parameter_server_weights(object(), {}, arch_major=10)


def test_mixed_blocks_preserve_already_ue8m0_payload_bytes():
    state=pair('x',0.7,shape=(129,257))
    state['x.weight_scale_inv'][0,0]=0.5
    saved=state['x.weight'][:128,:128].view(torch.uint8).clone()
    requantize_fp8_weights_(state,arch_major=10)
    assert torch.equal(saved,state['x.weight'][:128,:128].view(torch.uint8))
    assert state['x.weight_scale_inv'][0,0]==0.5


def test_native_capability_is_checked_before_checkpoint_loading_and_publication():
    import ast
    from pathlib import Path
    from batchgen.models.glm.glm5.weight_ue8m0 import require_parameter_server_ue8m0
    with pytest.raises(RuntimeError,match='rebuild'):
        require_parameter_server_ue8m0(object(),arch_major=10)
    with pytest.raises(RuntimeError,match='undefined'):
        require_parameter_server_ue8m0(object(),arch_major=11)
    require_parameter_server_ue8m0(object(),arch_major=9)
    root=Path(__file__).resolve().parents[2]
    tree=ast.parse((root/'batchgen/models/glm/glm5/glm5_parameter_server.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
    init=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='Init')
    calls={}
    for n in ast.walk(init):
        if isinstance(n,ast.Call):
            name=ast.unparse(n.func)
            calls[name]=n.lineno
    assert calls['require_parameter_server_ue8m0'] < calls['self.parameter_server.Init']
    assert calls['self.parameter_server.Init'] < calls['prepare_parameter_server_weights']
    assert calls['prepare_parameter_server_weights'] < next(n.lineno for n in init.body if isinstance(n,ast.Return))
    model=ast.parse((root/'batchgen/models/glm/glm5/model.py').read_text())
    mtp=next(n for n in model.body if isinstance(n,ast.ClassDef) and n.name=='Glm5MTPHead')
    assert [ast.unparse(b) for b in mtp.bases] == ['Glm5DecoderLayer']
