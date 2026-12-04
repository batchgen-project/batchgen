"""CPU correctness checks for the HY4 A49B wrapper draft."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from batchgen.models.hy.hy_v4.model import (
    HyV4HCPre,
    HyV4IndexerProjections,
    HyV4IndexerSelection,
    HyV4MLA,
    HyV4MLP,
    HyV4MoE,
    HyV4RMSNorm,
    HyV4RotaryEmbedding,
    hy4_hc_post,
)
from batchgen.models.hy.hy_v4.wrappers import HyV4AttnWrapper, HyV4ExpertWrapper
from batchgen.models.wrappers import AttnWrapperBase

from .test_hy_v4_config import _tiny_cfg


def _attention_module(cfg):
    cfg.index_n_heads = 3
    cfg.index_head_dim = 8
    mla = HyV4MLA(cfg, 0)
    mla.rotary_emb = HyV4RotaryEmbedding(
        cfg.qk_rope_head_dim, cfg.max_position_embeddings, base=cfg.rope_theta,
    )
    mla.indexer = HyV4IndexerProjections(cfg)
    return mla


def _run_phase(wrapper, inputs):
    if wrapper.phase_state.phase == "decode":
        return wrapper(hidden_states=inputs[:, -1:], past_hidden_states=inputs[:, :-1])[0]
    return wrapper(hidden_states=inputs)[0]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_gate_is_elementwise_before_o_proj(phase, monkeypatch):
    torch.manual_seed(0)
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "phase", phase)
    cfg = _tiny_cfg()
    mla = _attention_module(cfg)
    wrapper = HyV4AttnWrapper(mla, 0, None, None, cfg)
    inputs = torch.randn(1, 5, cfg.hidden_size)
    captured = []

    def capture_input(_module, args):
        captured.append(args[0].detach().clone())

    handle = mla.o_proj.register_forward_pre_hook(capture_input)
    try:
        _run_phase(wrapper, inputs)
        gate1 = torch.sigmoid(mla.linear_gate(inputs)).detach()
        with torch.no_grad():
            mla.linear_gate.weight.mul_(-0.5)
        _run_phase(wrapper, inputs)
        gate2 = torch.sigmoid(mla.linear_gate(inputs)).detach()
    finally:
        handle.remove()

    before, after = captured
    assert not torch.allclose(before, after)
    torch.testing.assert_close(after * gate1, before * gate2, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_sinks_change_the_per_head_softmax_denominator(phase, monkeypatch):
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "phase", phase)
    cfg = _tiny_cfg()
    mla = _attention_module(cfg)
    wrapper = HyV4AttnWrapper(mla, 0, None, None, cfg)
    inputs = torch.zeros(1, 2, cfg.hidden_size)
    inputs[0, :, 0] = 1

    with torch.no_grad():
        for param in mla.parameters():
            param.zero_()
        mla.kv_a_proj_with_mqa.weight[0, 0] = 1
        mla.kv_a_layernorm.weight.fill_(1)
        # Zero Q gives zero scores. Give each head a nonzero value in lane 0.
        head_width = cfg.qk_nope_head_dim + cfg.v_head_dim
        for head in range(cfg.num_attention_heads):
            mla.kv_b_proj.weight[head * head_width + cfg.qk_nope_head_dim, 0] = 1
            mla.o_proj.weight[head, head * cfg.v_head_dim] = 1
        mla.learnable_sink_param.fill_(-float("inf"))
    without_sink = _run_phase(wrapper, inputs)[..., :2]
    assert torch.all(without_sink > 0)

    with torch.no_grad():
        mla.learnable_sink_param.copy_(torch.tensor([1.0, 2.0]).log())
    with_sink = _run_phase(wrapper, inputs)[..., :2]
    # For n visible keys and sink log(s), the value ratio is n / (n + s).
    ratios = torch.tensor([[1 / 2, 1 / 3], [2 / 3, 1 / 2]])
    if phase == "decode":
        ratios = ratios[-1:]
    torch.testing.assert_close(with_sink, without_sink * ratios)


def test_indexer_rope_preserves_query_and_key_prefix_bits():
    torch.manual_seed(5)
    cfg = _tiny_cfg()
    mla = _attention_module(cfg)
    wrapper = HyV4AttnWrapper(mla, 0, None, None, cfg)
    inputs = torch.randn(1, 5, cfg.hidden_size)
    positions = torch.arange(5)
    captured = []
    handle = mla.indexer.register_forward_hook(
        lambda _module, _inputs, output: captured.append(output),
    )
    try:
        wrapper(hidden_states=inputs, position_ids=positions)
        wrapper(hidden_states=inputs, position_ids=positions + 7)
    finally:
        handle.remove()

    (q1, k1, _), (q2, k2, _) = captured
    front = cfg.index_head_dim - cfg.qk_rope_head_dim
    for before, after in ((q1, q2), (k1, k2)):
        assert torch.equal(before[..., :front].view(torch.int32), after[..., :front].view(torch.int32))
        assert not torch.equal(before[..., front:], after[..., front:])


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_indexer_rows_change_wrapper_output_and_are_shared(phase, monkeypatch):
    torch.manual_seed(24)
    cfg = _tiny_cfg()
    cfg.index_topk = 1
    cfg.indexer_types[:4] = ["full", "shared", "full", "shared"]
    mla = _attention_module(cfg)
    mla.bfloat16()
    mla.rotary_emb.float()
    full = HyV4AttnWrapper(mla, 0, None, None, cfg)
    shared_mla = HyV4MLA(cfg, 1).bfloat16()
    shared_mla.rotary_emb = mla.rotary_emb
    shared = HyV4AttnWrapper(shared_mla, 1, None, None, cfg)
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "phase", phase)
    inputs = torch.randn(1, 3, cfg.hidden_size, dtype=torch.bfloat16)
    options = {"attention_mask": torch.tensor([[True, True, False]])}
    if phase == "decode":
        options["past_hidden_states"] = inputs[:, :-1]
    query = inputs[:, -1:] if phase == "decode" else inputs
    selection = HyV4IndexerSelection()

    def project(hidden, positions):
        assert hidden.shape[0] == len(positions) == 3
        q = torch.ones(3, 1, 1, dtype=hidden.dtype)
        k = torch.tensor(scores, dtype=hidden.dtype).view(3, 1)
        return q, k, torch.ones(3, 1)

    monkeypatch.setattr(full, "project_indexer", project)

    def run_both():
        full_out = full(query, indexer_selection=selection, **options)[0]
        shared_out = shared(query, indexer_selection=selection, **options)[0]
        return full_out, shared_out

    with pytest.raises(ValueError, match="preceding full layer"):
        shared(query, **options)

    scores = [3, 1, 10]
    first = run_both()
    assert selection.indices[-1].tolist() == [0]
    same = run_both()
    scores = [1, 3, 10]
    second = run_both()
    assert selection.indices[-1].tolist() == [1]

    for module, before, repeated, after in zip((mla, shared_mla), first, same, second, strict=True):
        torch.testing.assert_close(before, repeated, rtol=0, atol=0)
        assert not torch.equal(before[:, -1], after[:, -1])
        for key, actual in enumerate((before, after)):
            mask = inputs.new_full((3, 3), -torch.inf)
            mask[:, key] = 0
            expected = module(inputs, attention_mask=mask)[0]
            torch.testing.assert_close(actual[:, -1], expected[:, -1], rtol=0, atol=0)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_indexer_padding_and_masked_key_contribute_zero(phase, monkeypatch):
    cfg = _tiny_cfg()
    cfg.index_topk = 2
    mla = _attention_module(cfg)
    wrapper = HyV4AttnWrapper(mla, 0, None, None, cfg)
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "phase", phase)

    # Only V depends on hidden lane 0. Q, K, the gate logits and the sink are zero.
    with torch.no_grad():
        for param in mla.parameters():
            param.zero_()
        mla.kv_a_proj_with_mqa.weight[0, 0] = 1
        mla.kv_a_layernorm.weight.fill_(1)
        mla.kv_b_proj.weight[cfg.qk_nope_head_dim, 0] = 1
        mla.o_proj.weight[0, 0] = 1

    inputs = torch.zeros(1, 2, cfg.hidden_size)
    inputs[0, :, 0] = torch.tensor([-1.0, 1.0])
    positions = torch.tensor([8, 9])
    mask = torch.tensor([[False, True]])
    selection = HyV4IndexerSelection()

    def run(context, position_ids, attention_mask):
        if phase == "decode":
            output = wrapper(
                hidden_states=context[:, -1:], past_hidden_states=context[:, :-1],
                position_ids=position_ids, attention_mask=attention_mask,
                indexer_selection=selection,
            )[0]
        else:
            output = wrapper(
                hidden_states=context, position_ids=position_ids,
                attention_mask=attention_mask, indexer_selection=selection,
            )[0]
        return output[:, -1:]

    padded = run(inputs, positions, mask)
    assert selection.indices[-1].tolist() == [1, -1]

    changed = inputs.clone()
    changed[0, 0, 0] = 1
    changed_masked = run(changed, positions, mask)
    assert selection.indices[-1].tolist() == [1, -1]
    torch.testing.assert_close(padded, changed_masked, rtol=0, atol=0)

    unmasked = torch.ones_like(mask)
    assert not torch.equal(run(inputs, positions, unmasked), run(changed, positions, unmasked))

    cfg.index_topk = 1
    removed = run(inputs[:, 1:], positions[1:], mask[:, 1:])
    assert selection.indices[-1].tolist() == [0]
    torch.testing.assert_close(padded, removed, rtol=0, atol=0)


def test_ihc_wraps_attention_and_mlp():
    torch.manual_seed(12)
    cfg = _tiny_cfg()
    cfg.intermediate_size = 8
    mla = _attention_module(cfg)
    wrapper = HyV4AttnWrapper(mla, 0, None, None, cfg)
    hc_attn_pre, hc_mlp_pre = HyV4HCPre(cfg), HyV4HCPre(cfg)
    input_norm, post_attn_norm = HyV4RMSNorm(cfg.hidden_size), HyV4RMSNorm(cfg.hidden_size)
    mlp = HyV4MLP(cfg)
    carrier = torch.randn(3, 4, cfg.hidden_size)
    mask = torch.full((3, 3), float("-inf")).triu(1)

    reduced, post = hc_attn_pre(carrier)
    attn_out, _, _ = mla(input_norm(reduced).unsqueeze(0), attention_mask=mask)
    attn_out = attn_out.squeeze(0)
    after_attn = hy4_hc_post(attn_out, carrier, post)
    reduced, post = hc_mlp_pre(after_attn)
    expected = hy4_hc_post(mlp(post_attn_norm(reduced)), after_attn, post)

    output = wrapper.forward_layer(
        carrier, hc_attn_pre=hc_attn_pre, hc_mlp_pre=hc_mlp_pre,
        input_layernorm=input_norm, post_attention_layernorm=post_attn_norm,
        mlp_fn=mlp, attention_mask=mask,
    )
    assert output.shape == carrier.shape
    torch.testing.assert_close(output, expected)


def test_ihc_refuses_disabled_enable_ihc_at_construction():
    cfg = _tiny_cfg()
    cfg.enable_ihc = False
    with pytest.raises(ValueError, match="enable_ihc"):
        HyV4AttnWrapper(None, 0, None, None, cfg)


def test_ihc_triton_request_raises_at_construction():
    cfg = _tiny_cfg()
    with pytest.raises(NotImplementedError, match="HyV4 iHC triton backend"):
        HyV4AttnWrapper(None, 0, None, None, cfg, ihc_backend="triton")


def test_triton_attention_config_raises_at_construction():
    cfg = _tiny_cfg()
    cfg._attn_implementation = "triton"
    with pytest.raises(NotImplementedError, match="_attn_implementation='triton'"):
        HyV4AttnWrapper(None, 0, None, None, cfg)


def test_streamed_attention_restores_weights_and_releases_lease():
    torch.manual_seed(3)
    cfg = _tiny_cfg()
    mla = _attention_module(cfg)
    names = (
        "q_a_proj.weight", "q_b_proj.weight", "kv_a_proj_with_mqa.weight",
        "kv_b_proj.weight", "o_proj.weight", "linear_gate.weight", "learnable_sink_param",
    )
    weights = {name: mla.get_parameter(name).detach().clone() for name in names}
    weights["o_proj.weight"].zero_()
    original_o_proj = mla.o_proj.weight.detach().clone()
    leases = []

    def get_weights(key):
        leases.append(("get", key))
        return weights

    core = SimpleNamespace(
        get_weights=get_weights,
        free_weights_buffer_async=lambda key: leases.append(("free", key)),
    )
    wrapper = HyV4AttnWrapper(mla, 0, core, None, cfg, persistent=False)
    inputs = torch.randn(1, 2, cfg.hidden_size)
    output, _, _ = wrapper(hidden_states=inputs)
    torch.testing.assert_close(output, torch.zeros_like(output))
    with pytest.raises(ValueError, match="position_ids"):
        wrapper(hidden_states=inputs, position_ids=torch.arange(3))
    assert leases == [("get", "attn_0"), ("free", "attn_0")] * 2
    torch.testing.assert_close(mla.o_proj.weight, original_o_proj)


@pytest.mark.parametrize("expert_idx", [-1, 0])
def test_resident_expert_clamps_only_the_routed_activation(expert_idx):
    cfg = _tiny_cfg()
    cfg.n_routed_experts = cfg.num_local_experts = 2
    cfg.moe_intermediate_size = 1
    cfg.swiglu_limit = 2.0
    moe = HyV4MoE(cfg)
    with torch.no_grad():
        moe.experts_gate_up[0].fill_(1)
        moe.experts_down[0].fill_(1)
        moe.shared_gate_proj.weight.fill_(1)
        moe.shared_up_proj.weight.fill_(1)
        moe.shared_down_proj.weight.fill_(1)
    wrapper = HyV4ExpertWrapper(moe, 1, expert_idx, None, None, cfg, persistent=True)
    inputs = torch.zeros(1, cfg.hidden_size)
    inputs[0, 0] = 3.0
    expected_activation = torch.tensor(3.0 if expert_idx == -1 else 2.0)
    expected = (F.silu(expected_activation) * expected_activation).expand_as(inputs)
    torch.testing.assert_close(wrapper(inputs), expected)
