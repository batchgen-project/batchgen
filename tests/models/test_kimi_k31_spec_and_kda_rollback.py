"""CPU-only Kimi speculative transactions, independent KDA oracle and model seams.

No test in this module is skipped for missing accelerator dependencies. The
shared import-only Triton shim and FLA module constructors allow the real
model/layer bodies to run on CPU; all KDA math under test is tensor PyTorch.
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.triton_cpu_stub import install_triton_cpu_stub
from tests.kimi_k31_dsa_refs import install_fla_shim

install_triton_cpu_stub()
install_fla_shim()

from batchgen.kv_cache.kda_state_gpu_manager import KDAStateGPUConfig, KDAStateGPUManager
from batchgen.models.moonshotai.kimi_k3 import kda_reference as oracle
from batchgen.models.moonshotai.kimi_linear import kda_spec_verify as spec
from batchgen.models.moonshotai.kimi_linear.config import KimiLinearConfig
from batchgen.models.moonshotai.kimi_linear.model import KimiLinearForCausalLM
from batchgen.models.moonshotai.kimi_linear.layer_body import (
    KimiLayerBodyOps, run_kimi_block_residual_layer_body,
)
from batchgen.models.moonshotai.kimi_linear.whole_model_cuda_graph_segments import (
    KimiK3WholeModelSegment,
)
from batchgen.models.moonshotai.kimi_linear.vocab_parallel import (
    VocabParallelEmbedding, VocabParallelLMHead,
)


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def manager(*, layers=3, slots=9, dtype=torch.bfloat16, mapping=None):
    result = KDAStateGPUManager(config=KDAStateGPUConfig(
        num_kda_layers=layers, num_state_items=slots, num_heads=2, head_dim=4,
        conv_width=4, conv_dtype=dtype, logical_to_physical_layer=mapping,
    ), device="cpu")
    result.initialize()
    rng = torch.Generator().manual_seed(217)
    for pool in pools(result):
        pool.copy_(torch.randn(pool.shape, generator=rng) * 0.2)
    return result


def pools(mgr):
    return (mgr.get_recurrent_tensors(), *mgr.get_conv_tensors())


def snapshot(mgr):
    return tuple(pool.clone() for pool in pools(mgr))


def projected(batch, width, dtype, seed, lower_bound=-5.0):
    rng = torch.Generator().manual_seed(seed)
    def rand(*shape):
        return (torch.randn(shape, generator=rng) * 0.3).to(dtype)
    return spec.KDAVerifyInputs(
        *(rand(batch, width, 2, 4) for _ in range(4)), rand(batch, width, 2),
        torch.tensor([0.2, -0.7]), torch.linspace(-0.4, 0.6, 8),
        tuple(rand(8, 1, 4) for _ in range(3)),
        (rand(8), None, rand(8)), lower_bound=lower_bound,
    )


def independent_token(states, inputs, row, step):
    """Independent conv oracle + the vendored FLA torch recurrence, one row.

    Double multiply-add followed by an FP32 cast models each conv FMA's
    single rounding. It does not call any speculative implementation helper.
    """
    recurrent, *convs = states
    values, shifted = [], []
    for raw, conv, weight, bias in zip(
        (inputs.q, inputs.k, inputs.v), convs, inputs.conv_weights, inputs.conv_biases
    ):
        x = raw[row:row + 1, step].flatten(1)
        window = torch.cat((conv, x.unsqueeze(-1)), dim=-1)
        weight = weight.reshape(8, 4)
        acc = torch.zeros_like(x, dtype=torch.float32)
        if bias is not None:
            acc += bias.float()
        for tap in range(4):
            acc = (acc.double() + window[:, :, tap].double() * weight[:, tap].double()).float()
        values.append((acc / (1 + torch.exp(-acc))).to(raw.dtype).reshape(1, 1, 2, 4))
        shifted.append(window[:, :, 1:].clone())
    q, k, v = values
    q, k = oracle.l2norm_ref(q), oracle.l2norm_ref(k)
    gate_fn = oracle.naive_kda_gate if inputs.lower_bound is None else oracle.naive_kda_lowerbound_gate
    gate_args = {} if inputs.lower_bound is None else {"lower_bound": inputs.lower_bound}
    g = gate_fn(inputs.g[row:row + 1, step:step + 1], inputs.A_log, inputs.dt_bias, **gate_args)
    out, state = oracle.naive_recurrent_kda(
        q, k, v, g, inputs.beta[row:row + 1, step:step + 1].float().sigmoid(),
        initial_state=recurrent, output_final_state=True, scale=inputs.scale,
    )
    return out[:, 0], (state, *shifted)


@pytest.mark.parametrize("tier", ["checkpoint", "readonly_recompute"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("k", [1, 3, 15])
def test_gold_multiround_parity(tier, dtype, k, record_property):
    batch, width = 6, k + 1
    mgr = manager(dtype=dtype)
    work = mgr.allocate_spec_checkpoint_workspace(batch + 2, width + 2)
    slots = torch.tensor([5, 1, 7, 0, 6, 3], dtype=torch.int32)
    counts_base = [0, 1, 2, k, width, 1]
    maximum = dict(output=0.0, recurrent=0.0, conv=0.0)
    for round_idx in range(3):
        counts_list = counts_base[round_idx:] + counts_base[:round_idx]
        counts = torch.tensor(counts_list, dtype=torch.int32)
        before = snapshot(mgr)
        expected = tuple(p.clone() for p in before)
        saved_layers = []
        for layer in range(3):
            inputs = projected(batch, width, dtype, 900 + round_idx * 3 + layer,
                               lower_bound=None if layer == 1 else -5.0)
            live = tuple(p[layer] for p in pools(mgr))
            if tier == "checkpoint":
                out = spec.kda_verify_step_with_checkpoints(*live, slots, inputs, *work.layer(layer))
            else:
                out, saved = spec.kda_verify_step_readonly(*live, slots, inputs)
                assert saved is inputs  # no projection copy or re-projection
                saved_layers.append(saved)
            # Aborted verification is safe even after all positions executed.
            assert all(torch.equal(a, b) for a, b in zip(before, pools(mgr)))
            for row, count in enumerate(counts_list):
                slot = int(slots[row])  # CPU oracle only; never production code.
                state = tuple(p[layer, slot:slot + 1].clone() for p in before)
                for step in range(width):
                    value, state = independent_token(state, inputs, row, step)
                    diff = (value[0].float() - out[row, step].float()).abs().max().item()
                    maximum['output'] = max(maximum['output'], diff)
                    # Check the entire causal output, including rejected suffix.
                    torch.testing.assert_close(value[0], out[row, step], rtol=0, atol=1e-5)
                    if step + 1 == count:
                        for pool, new in zip(expected, state):
                            pool[layer, slot].copy_(new[0])
        if tier == "checkpoint":
            mgr.commit_from_checkpoints(slots, counts, *(t[:, :, :width] for t in work.tensors()))
        else:
            mgr.commit_readonly_advance(slots, counts, saved_layers, spec.kda_advance_accepted_only)
        for pool_idx, (actual, wanted, original) in enumerate(zip(pools(mgr), expected, before)):
            error = (actual.float() - wanted.float()).abs().max().item()
            key = 'recurrent' if pool_idx == 0 else 'conv'
            maximum[key] = max(maximum[key], error)
            if pool_idx == 0:
                torch.testing.assert_close(actual, wanted, rtol=0, atol=1e-5)
            else:
                assert torch.equal(actual, wanted)
            for row, count in enumerate(counts_list):
                if count == 0:
                    assert torch.equal(actual[:, slots[row]], original[:, slots[row]])
            for untouched in (2, 4, 8):
                assert torch.equal(actual[:, untouched], original[:, untouched])
    for name, value in maximum.items():
        record_property(f"{name}_max_abs_diff", value)
    record_property("aborted_verify_bit_identical", True)
    record_property("zero_accept_bit_identical", True)
    print(f"PARITY tier={tier} dtype={dtype} K={k} rounds=3 max_abs_diff={maximum} "
          "abort_equal=True zero_accept_equal=True")


@pytest.mark.parametrize("heads,expected", [(12, 56_171_520), (96, 449_372_160)])
@pytest.mark.parametrize("batch", [1, 8, 32])
@pytest.mark.parametrize("k", [1, 3, 15])
def test_exact_byte_identity_and_tier(heads, expected, batch, k):
    cfg = KDAStateGPUConfig(69, 1, heads, 128, conv_width=4)
    mgr = KDAStateGPUManager(config=cfg, device="cpu")  # no large allocation
    assert cfg.per_sequence_state_bytes() == expected
    assert mgr.per_sequence_state_bytes() == expected
    required = batch * (k + 1) * expected
    assert mgr.select_speculative_kda_tier(batch, k + 1, checkpoint_budget_bytes=required) == "checkpoint"
    assert mgr.select_speculative_kda_tier(batch, k + 1, checkpoint_budget_bytes=required - 1) == "readonly_recompute"


def test_bytes_use_every_geometry_and_dtype_field():
    cfg = KDAStateGPUConfig(3, 7, 5, 6, conv_dim=17, conv_width=7,
                            recurrent_dtype=torch.float64, conv_dtype=torch.float32)
    assert cfg.per_sequence_state_bytes() == 3 * 5 * 6 * 6 * 8 + 3 * 3 * 17 * 6 * 4


@pytest.mark.parametrize("batch,width,budget", [(-1, 1, 0), (0, 0, 0), (1, 1, -1),
                                                (1.5, 2, 3), (1, True, 3)])
def test_invalid_tier_arguments(batch, width, budget):
    with pytest.raises(ValueError):
        manager().select_speculative_kda_tier(batch, width, checkpoint_budget_bytes=budget)


def test_workspace_lifecycle_and_layer_views():
    mgr = manager()
    workspace = mgr.allocate_spec_checkpoint_workspace(6, 16)
    assert workspace.rec_ckpts.shape == (3, 6, 16, 2, 4, 4)
    assert workspace.conv_q_ckpts.shape == (3, 6, 16, 8, 3)
    assert workspace.rec_ckpts.dtype == torch.float32
    assert workspace.conv_q_ckpts.dtype == torch.bfloat16
    assert mgr.allocate_spec_checkpoint_workspace(6, 16) is workspace
    assert mgr.get_spec_checkpoint_workspace() is workspace
    assert workspace.layer(1)[0].data_ptr() == workspace.rec_ckpts[1].data_ptr()
    with pytest.raises(ValueError):
        mgr.allocate_spec_checkpoint_workspace(6, 17)
    mgr.destroy()
    mgr.initialize()
    with pytest.raises(RuntimeError, match="setup"):
        mgr.get_spec_checkpoint_workspace()


@pytest.mark.parametrize("tier", ["checkpoint", "readonly_recompute"])
@pytest.mark.parametrize("batch", [0, 5])
def test_empty_padding_and_duplicate_zero_rows(tier, batch):
    mgr = manager(layers=1)
    before = snapshot(mgr)
    slots = torch.tensor([2, -1, 2, 0, 2][:batch], dtype=torch.int32)
    counts = torch.tensor([0, 0, 2, 0, 0][:batch], dtype=torch.int32)
    inputs = projected(batch, 4, torch.bfloat16, 17)
    expected = tuple(p.clone() for p in before)
    if batch:
        state = tuple(p[0, 2:3].clone() for p in before)
        for step in range(2):
            _, state = independent_token(state, inputs, 2, step)
        for pool, new in zip(expected, state):
            pool[0, 2].copy_(new[0])
    if tier == 'checkpoint':
        work = mgr.allocate_spec_checkpoint_workspace(batch, 4)
        output = spec.kda_verify_step_with_checkpoints(
            *(p[0] for p in pools(mgr)), slots, inputs, *work.layer(0))
        assert all(torch.equal(a, b) for a, b in zip(before, pools(mgr)))
        mgr.commit_from_checkpoints(slots, counts, *work.tensors())
    else:
        output, saved = spec.kda_verify_step_readonly(*(p[0] for p in pools(mgr)), slots, inputs)
        assert all(torch.equal(a, b) for a, b in zip(before, pools(mgr)))
        mgr.commit_readonly_advance(slots, counts, [saved], spec.kda_advance_accepted_only)
    assert output.shape == (batch, 4, 2, 4)
    for a, b in zip(pools(mgr), expected):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
    assert mgr.select_speculative_kda_tier(0, 1, checkpoint_budget_bytes=0) == 'readonly_recompute'


@pytest.mark.parametrize("slots,counts", [([1, 1], [1, 2]), ([1, 2], [-1, 1]),
                                          ([1, 2], [5, 0]), ([-1, 2], [1, 0])])
def test_invalid_commit_fails_before_mutation(slots, counts):
    mgr = manager()
    before = snapshot(mgr)
    workspace = mgr.allocate_spec_checkpoint_workspace(2, 4)
    with pytest.raises(RuntimeError):
        mgr.commit_from_checkpoints(torch.tensor(slots), torch.tensor(counts), *workspace.tensors())
    assert all(torch.equal(a, b) for a, b in zip(before, pools(mgr)))


def tiny_model(num_layers=5, *, moe=False):
    mla = set(range(3, num_layers - 1, 4)) | {num_layers - 1}
    cfg = KimiLinearConfig(
        vocab_size=24, hidden_size=8, intermediate_size=16, num_hidden_layers=num_layers,
        num_attention_heads=2, num_key_value_heads=2, kv_lora_rank=4, q_lora_rank=4,
        qk_nope_head_dim=4, qk_rope_head_dim=2, v_head_dim=4,
        first_k_dense_replace=1 if moe else num_layers,
        n_routed_experts=2, num_local_experts=2, num_experts_per_tok=1, moe_intermediate_size=8,
        attn_res_block_size=12 if num_layers == 93 else 2,
        pad_token_id=0, linear_attn_config={
            "kda_layers": [i + 1 for i in range(num_layers) if i not in mla],
            "num_heads": 2, "head_dim": 4, "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0, "use_full_rank_gate": True,
        },
    )
    torch.manual_seed(714)
    model = KimiLinearForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith('dt_bias'):
                p.fill_(0.1)
            elif 'conv1d.weight' in name:
                p.normal_(0, 0.2)
    return model


def install_layer_math(model):
    for i, layer in enumerate(model.model.layers):
        layer._run_attn = lambda x, *args, _i=i, **kwargs: x * (0.02 + 0.001 * _i)
        layer._run_ffn = lambda x, _i=i: x * (0.03 + 0.001 * _i)


def test_eager_taps_snapshot_block_residual_partial_sums():
    model = tiny_model(15)
    install_layer_math(model)
    ids = torch.tensor([[1, 2, 3], [3, 2, 1]])
    indices = (0, 1, 2, 12, 14)
    trace = {}
    handles = [model.model.layers[i].register_forward_hook(
        lambda module, args, result, i=i: trace.__setitem__(i, result[0].clone())) for i in indices]
    with torch.no_grad():
        plain = model.model(input_ids=ids)
        explicit_empty = model.model(input_ids=ids, capture_layer_indices=())
        hidden, taps = model.model(input_ids=ids, capture_layer_indices=indices)
        assert torch.equal(hidden, plain) and torch.equal(plain, explicit_empty)
        for i in indices:
            assert torch.equal(taps[i], trace[i])
        buffers = {i: torch.empty_like(taps[i]) for i in indices}
        hidden2, taps2 = model.model(input_ids=ids, capture_layer_indices=indices, capture_buffers=buffers)
        assert torch.equal(hidden2, plain)
        assert all(taps2[i] is buffers[i] and torch.equal(taps[i], taps2[i]) for i in indices)
        logits, lm_taps = model(input_ids=ids, capture_layer_indices=indices)
        assert torch.equal(logits, model.lm_head(plain))
        assert set(lm_taps) == set(indices)
    for handle in handles:
        handle.remove()
    with pytest.raises(ValueError):
        model.model(input_ids=ids, capture_layer_indices=(0, 0))
    with pytest.raises(ValueError):
        model.model(input_ids=ids, capture_layer_indices=(15,))


def test_whole_graph_taps_use_static_buffers_and_both_ffn_paths(monkeypatch):
    model = tiny_model(5)
    install_layer_math(model)
    bucket, hidden = 3, 8
    bank = torch.zeros(bucket, 3, hidden)
    statics = {bucket: SimpleNamespace(block_residual=bank)}
    segments, moes = [], {}
    for i, layer in enumerate(model.model.layers):
        fold = i % 2 == 0
        def forward(x, *, mla_schedule, kda_cu_seqlens, layer=layer, fold=fold):
            before = (layer.layer_idx + 1) // 2
            def append(prefix, active):
                bank[:, active.shape[1]].copy_(prefix)
                return bank[:, :active.shape[1] + 1]
            out = run_kimi_block_residual_layer_body(
                layer=layer, hidden_states=x, block_residual=bank[:, :before],
                ops=KimiLayerBodyOps(attn=lambda t: (layer._run_attn(t), {}),
                                     ffn=layer._run_ffn if fold else None, append_boundary=append),
            )
            out.pop('block_residual')
            return out
        segments.append(SimpleNamespace(is_kda=layer.is_linear_attn, fold_ffn=fold, forward=forward))
        if not fold:
            moes[i] = SimpleNamespace(forward=lambda *, padded, local, num_valid_tokens, layer=layer:
                                     {"moe_output": layer._run_ffn(padded)})
    def make(indices):
        segment = KimiK3WholeModelSegment(
            model=model, layer_segments=segments, moe_segments=moes, statics=statics,
            tp_size=1, tp_rank=0, device=torch.device('cpu'), hidden_size=hidden,
            dtype=torch.float32, max_bucket_size=bucket, capture_layer_indices=indices,
        )
        monkeypatch.setattr(segment, '_get_mla_schedule', lambda bucket: None)
        segment.setup_static_buffers(bucket)
        return segment
    plain, tapped = make(()), make((0, 1, 2, 4))
    ids, valid = torch.tensor([[1], [2], [3]]), torch.tensor([2], dtype=torch.int32)
    with torch.no_grad():
        base = plain.forward(input_ids=ids, num_valid_tokens=valid)
        result = tapped.forward(input_ids=ids, num_valid_tokens=valid)
        assert torch.equal(base['hidden_states'], result['hidden_states'])
        eager, taps = model.model(input_ids=ids, capture_layer_indices=(0, 1, 2, 4))
        torch.testing.assert_close(result['hidden_states'][:2], eager[:2], atol=1e-6, rtol=0)
        for i in (0, 1, 2, 4):
            torch.testing.assert_close(result[f'hidden_layer_{i}'][:2], taps[i][:2], atol=1e-6, rtol=0)
            assert not torch.count_nonzero(result[f'hidden_layer_{i}'][2:])
        ptrs = {k: v.data_ptr() for k, v in result.items() if k != 'hidden_states'}
        tapped.setup_static_buffers(bucket)
        again = tapped.forward(input_ids=ids + 1, num_valid_tokens=valid)
        assert all(again[k].data_ptr() == ptr for k, ptr in ptrs.items())
        assert set(tapped.get_static_output_specs(bucket)) == set(result)
    tapped.release_static_buffers(bucket)
    assert bucket not in tapped._capture_buffers


class CallableEmbedding(VocabParallelEmbedding):
    """TP vocabulary test double whose public weight is deliberately inaccessible."""
    def __init__(self, inner):
        nn.Module.__init__(self)
        self.inner = inner
        self.calls = 0

    @property
    def weight(self):
        raise AssertionError('the speculative interface must call the embedding module')

    def forward(self, ids):
        self.calls += 1
        return self.inner(ids)


class CallableHead(VocabParallelLMHead):
    def __init__(self, inner):
        nn.Module.__init__(self)
        self.inner = inner
        self.calls = 0

    @property
    def weight(self):
        raise AssertionError('the speculative interface must call the vocabulary head')

    def forward(self, hidden):
        self.calls += 1
        return self.inner(hidden)


@pytest.mark.parametrize('num_layers', [5, 93])
def test_target_interface_hybrid_stack_and_both_tiers(num_layers):
    model = tiny_model(num_layers)
    model.model.embed_tokens = CallableEmbedding(model.model.embed_tokens)
    model.lm_head = CallableHead(model.lm_head)
    # The real serving last-token hook: all verify positions must survive it.
    model.lm_head.register_forward_pre_hook(lambda module, args: args[0][:, -1, :].unsqueeze(1))
    kda_layers = [layer.layer_idx for layer in model.model.layers if layer.is_linear_attn]
    mla_layers = [layer.layer_idx for layer in model.model.layers if not layer.is_linear_attn]
    if num_layers == 93:
        assert len(kda_layers) == 69
        assert mla_layers == [*range(3, 92, 4), 92]
    # Exercise a nonidentity logical-to-physical layer map as well.
    mapping = [-1] * num_layers
    for physical, logical in enumerate(reversed(kda_layers)):
        mapping[logical] = physical
    mgr = manager(layers=len(kda_layers), dtype=torch.float32, mapping=mapping)
    for layer in model.model.layers:
        if layer.is_linear_attn:
            layer.self_attn.state_manager = mgr
    interface = model.get_spec_target_interface()
    assert interface.kda_state_manager is mgr
    assert interface.embed_tokens is model.model.embed_tokens
    assert callable(interface.lm_head)
    assert interface.has_linear_attention_state and interface.supports_kda_spec_rollback
    ids = torch.tensor([[1, 2, 3, 4], [3, 4, 5, 6]])
    slots, counts = torch.tensor([2, 5]), torch.tensor([0, 3])
    mgr.allocate_spec_checkpoint_workspace(2, 4)
    original = snapshot(mgr)
    calls = []
    def mla_verify(module, hidden, *, layer_idx):
        calls.append((layer_idx, hidden.shape))
        # Explicit causal CPU attention operator at the production layer seam.
        denom = torch.arange(1, hidden.shape[1] + 1).view(1, -1, 1)
        return SimpleNamespace(attn_output=hidden.cumsum(1) / denom * 0.05)
    args = dict(input_ids=ids, slot_indices=slots, mla_verify_inputs={i: {} for i in mla_layers},
                mla_verify_fn=mla_verify, capture_layer_indices=(0, num_layers - 1))
    checkpoint = interface.verify_multi_token(**args, checkpoint_budget_bytes=10**9)
    assert checkpoint.tier == 'checkpoint'
    assert checkpoint.logits.shape == (2, 4, 24)
    assert set(checkpoint.mla_outputs) == set(mla_layers)
    assert set(checkpoint.captured_hidden_states) == {0, num_layers - 1}
    assert all(shape == (2, 4, 8) for _, shape in calls)
    assert [i for i, _ in calls] == mla_layers
    assert all(torch.equal(a, b) for a, b in zip(original, pools(mgr)))
    with pytest.raises(RuntimeError, match='outstanding'):
        interface.verify_multi_token(**args, checkpoint_budget_bytes=0)
    checkpoint.abort()
    assert all(torch.equal(a, b) for a, b in zip(original, pools(mgr)))
    checkpoint = interface.verify_multi_token(**args, checkpoint_budget_bytes=10**9)
    checkpoint.commit(counts)
    expected = snapshot(mgr)
    with pytest.raises(RuntimeError, match='closed'):
        checkpoint.commit(counts)
    for live, initial in zip(pools(mgr), original):
        live.copy_(initial)
    readonly = interface.verify_multi_token(**args, checkpoint_budget_bytes=0)
    assert readonly.tier == 'readonly_recompute'
    assert torch.equal(readonly.hidden_states, checkpoint.hidden_states)
    assert torch.equal(readonly.logits, checkpoint.logits)
    assert all(torch.equal(a, b) for a, b in zip(original, pools(mgr)))
    readonly.commit(counts)
    for a, b, initial in zip(pools(mgr), expected, original):
        assert torch.equal(a, b)
        assert torch.equal(a[:, 2], initial[:, 2])
    assert model.model.embed_tokens.calls == model.lm_head.calls == 3


def test_interface_refuses_missing_workspace_and_recovers_after_aborted_layer():
    model = tiny_model()
    mgr = manager(layers=3, dtype=torch.float32)
    interface = model.get_spec_target_interface(kda_state_manager=mgr)
    ids = torch.tensor([[1, 2]])
    args = dict(input_ids=ids, slot_indices=torch.tensor([0]),
                mla_verify_inputs={3: {}, 4: {}}, checkpoint_budget_bytes=10**9)
    before = snapshot(mgr)
    with pytest.raises(RuntimeError, match='workspace'):
        interface.verify_multi_token(**args)
    mgr.allocate_spec_checkpoint_workspace(1, 2)
    def fail(*a, **k):
        raise RuntimeError('synthetic attention failure')
    with pytest.raises(RuntimeError, match='synthetic'):
        interface.verify_multi_token(**args, mla_verify_fn=fail)
    assert interface._pending is None
    assert all(torch.equal(a, b) for a, b in zip(before, pools(mgr)))


# Reuse the existing DSA launch references, not an alternative attention path.
from tests.test_kimi_k31_dsa_decode_graph import refs as _imported_dsa_refs
from tests.test_kimi_k31_dsa_decode_graph import _clone_caches
from tests.test_kimi_k31_dsa_decode import _caches, _module, PAGE
from batchgen.models.moonshotai.kimi_linear import dsa_decode

dsa_refs = _imported_dsa_refs


@pytest.mark.usefixtures("dsa_refs")
@pytest.mark.parametrize('width', [2, 4, 16])
def test_dsa_multitoken_flat_queries_match_sequential_and_are_causal(width, monkeypatch):
    starts = torch.tensor([3, 9], dtype=torch.int32)  # include a page crossing and a sparse row
    module = _module().to(torch.bfloat16)
    # The production sparse kernel returns BF16. The shared arithmetic-only
    # CPU launch reference returns FP32; restore its documented output dtype.
    sparse_decode = dsa_decode.sparse_mla_decode
    monkeypatch.setattr(dsa_decode, 'sparse_mla_decode',
                        lambda *args, **kwargs: sparse_decode(*args, **kwargs).to(torch.bfloat16))
    primary, aux, _ = _caches([3 + width, 9 + width])
    primary.blocked = primary.blocked.to(torch.bfloat16)
    pseq, aseq = _clone_caches(primary, aux)
    hidden = torch.randn(2, width, 64, generator=torch.Generator().manual_seed(144)).bfloat16()
    common = dict(layer_idx=1, page_table=primary.page_table, aux_page_table=aux.page_table,
                  num_valid_sequences=torch.tensor([2], dtype=torch.int32), page_size_tokens=PAGE,
                  aux_page_size=PAGE, max_seqlen=primary.page_table.shape[1] * PAGE)
    with torch.no_grad():
        multi = dsa_decode.dsa_verify_multi_token(
            module, hidden, start_positions=starts, blocked_k=primary.blocked,
            aux_blocked_k=aux.blocked, **common,
        )
        single = []
        for step in range(width):
            single.append(dsa_decode.dsa_verify_multi_token(
                module, hidden[:, step:step + 1], start_positions=starts + step,
                blocked_k=pseq.blocked, aux_blocked_k=aseq.blocked, **common,
            ).attn_output)
    expected = torch.cat(single, dim=1)
    torch.testing.assert_close(multi.attn_output, expected, rtol=0, atol=1e-5)
    assert multi.attn_output.shape == (2, width, 64)
    assert multi.k_tensor.shape[:2] == (2, width)
    assert multi.index_k_fp8.dtype == torch.float8_e4m3fn
    assert multi.index_scales.dtype == torch.float32
    assert torch.equal(primary.blocked, pseq.blocked)
    assert torch.equal(aux.blocked, aseq.blocked)


def test_host_sync_ast_and_storage_dependency_direction():
    root = Path(__file__).resolve().parents[2]
    code = root / 'batchgen/models/moonshotai/kimi_linear'
    files = [code / 'kda_spec_verify.py', code / 'spec_target.py']
    methods = {
        'per_sequence_state_bytes', 'select_speculative_kda_tier',
        'for_verify', 'allocated_bytes', 'capacity_tokens',
        'allocate_spec_checkpoint_workspace', 'get_spec_checkpoint_workspace',
        'commit_from_checkpoints', 'commit_readonly_advance',
        'commit_speculative_state_rows', 'validate_speculative_rows', '_spec_size',
        'begin_speculative_verify', 'end_speculative_verify', 'require_speculative_verify_owner',
    }
    manager_tree = ast.parse((root / 'batchgen/kv_cache/kda_state_gpu_manager.py').read_text())
    trees = [ast.parse(path.read_text()) for path in files]
    trees += [n for n in ast.walk(manager_tree) if isinstance(n, ast.FunctionDef) and n.name in methods]
    dsa_tree = ast.parse((code / 'dsa_decode.py').read_text())
    trees += [n for n in ast.walk(dsa_tree) if isinstance(n, ast.FunctionDef) and n.name == 'dsa_verify_multi_token']
    graph_paths = ('cuda_graph_segments.py', 'moe_cuda_graph_segments.py',
                   'whole_model_cuda_graph_segments.py', 'vocab_parallel.py')
    for name in graph_paths:
        graph = ast.parse((code / name).read_text())
        trees.extend(n for n in ast.walk(graph) if isinstance(n, ast.FunctionDef)
                     and n.name in ('forward', '_graph_attention', '_mla_decode_graph_safe'))
    varlen = ast.parse((root / 'batchgen/attention/varlen_dispatch.py').read_text())
    trees.extend(n for n in ast.walk(varlen) if isinstance(n, ast.FunctionDef)
                 and n.name in ('_flashinfer_varlen_prefill', 'varlen_attention_func'))
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in {'item', 'tolist', 'synchronize', 'cpu', 'numpy'}, ast.unparse(node)
    for node in ast.walk(manager_tree):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or '').startswith('batchgen.models')
        elif isinstance(node, ast.Import):
            assert all(not alias.name.startswith('batchgen.models') for alias in node.names)


def test_checkpoint_alias_is_rejected_before_any_live_write():
    mgr = manager(layers=1, slots=1)
    before = snapshot(mgr)
    live = tuple(p[0] for p in pools(mgr))
    aliases = tuple(p.unsqueeze(1) for p in live)
    inputs = projected(1, 1, torch.bfloat16, 24)
    with pytest.raises(ValueError, match='independent storage'):
        spec.kda_verify_step_with_checkpoints(*live, torch.tensor([0]), inputs, *aliases)
    assert all(torch.equal(a, b) for a, b in zip(before, pools(mgr)))


def test_tap_buffers_must_not_alias_each_other_or_input():
    model = tiny_model()
    install_layer_math(model)
    hidden = torch.randn(2, 4, 8)
    shared = torch.empty_like(hidden)
    with pytest.raises(ValueError, match='independent storage'):
        model.model(inputs_embeds=hidden, capture_layer_indices=(0, 1),
                    capture_buffers={0: shared, 1: shared})
    before = hidden.clone()
    with pytest.raises(ValueError, match='independent storage'):
        model.model(inputs_embeds=hidden, capture_layer_indices=(0,), capture_buffers={0: hidden})
    assert torch.equal(hidden, before)
    model.model._release_block_residual()


@pytest.mark.parametrize('budget', [0, 10**9])
def test_manager_transaction_ownership_and_stable_slot_mapping(budget):
    model = tiny_model()
    mgr = manager(layers=3, dtype=torch.float32)
    mgr.allocate_spec_checkpoint_workspace(1, 2)
    first = model.get_spec_target_interface(kda_state_manager=mgr)
    second = model.get_spec_target_interface(kda_state_manager=mgr)
    slots = torch.tensor([2])
    args = dict(input_ids=torch.tensor([[1, 2]]), slot_indices=slots,
                checkpoint_budget_bytes=budget, mla_verify_inputs={3: {}, 4: {}},
                mla_verify_fn=lambda module, hidden, **kwargs: SimpleNamespace(attn_output=hidden * 0.1))
    before = snapshot(mgr)
    pending = first.verify_multi_token(**args)
    with pytest.raises(RuntimeError, match='outstanding'):
        second.verify_multi_token(**args)
    assert all(torch.equal(a, b) for a, b in zip(before, pools(mgr)))
    slots.fill_(5)  # simulate a caller refreshing its decode slot buffer
    pending.commit(torch.tensor([2]))
    for old, live in zip(before, pools(mgr)):
        assert torch.equal(old[:, 5], live[:, 5])
        assert not torch.equal(old[:, 2], live[:, 2])
    pending = second.verify_multi_token(**args)
    pending.abort()
    stale = first.verify_multi_token(**args)
    mgr.destroy()
    mgr.initialize()
    clean = snapshot(mgr)
    with pytest.raises(RuntimeError, match='no longer owns'):
        stale.commit(torch.tensor([2]))
    assert all(torch.equal(a, b) for a, b in zip(clean, pools(mgr)))


def test_verify_binds_resident_moe_and_refuses_host_reading_expert_paths():
    model = tiny_model(moe=True)
    mgr = manager(layers=3, dtype=torch.float32)
    with pytest.raises(RuntimeError, match='requires resident decode MoE'):
        model.get_spec_target_interface(kda_state_manager=mgr)
    calls = []
    class Resident:
        def forward(self, rows, gate):
            calls.append(tuple(rows.shape))
            return rows * 0.125
    def forbidden(*a, **k):
        raise AssertionError('generic eager/streamed MoE forward was reached')
    for layer in model.model.layers:
        if hasattr(layer, 'block_sparse_moe'):
            layer.block_sparse_moe._resident_ep_moe = Resident()
            layer.block_sparse_moe.forward = forbidden
    interface = model.get_spec_target_interface(kda_state_manager=mgr)
    before = snapshot(mgr)
    result = interface.verify_multi_token(
        input_ids=torch.tensor([[1, 2], [3, 4]]), slot_indices=torch.tensor([2, 5]),
        checkpoint_budget_bytes=0, mla_verify_inputs={3: {}, 4: {}},
        mla_verify_fn=lambda module, hidden, **kwargs: SimpleNamespace(attn_output=hidden * 0.1),
    )
    assert result.logits.shape == (2, 2, 24)
    assert calls == [(4, 8)] * 4
    assert all(torch.equal(a, b) for a, b in zip(before, pools(mgr)))
    result.abort()


@pytest.mark.parametrize("tokens", [0, 1, 6, 12])
def test_serving_reservation_charges_exact_workspace_and_retiles(tokens):
    model, mgr = tiny_model(5), manager(layers=3)
    interface = model.get_spec_target_interface(kda_state_manager=mgr)
    unit = mgr.per_sequence_state_bytes()
    charged = interface.reserve_speculative_state(max_batch=3, max_verify_width=4,
                                                  checkpoint_budget_bytes=tokens * unit)
    assert charged == tokens * unit == interface.checkpoint_budget_bytes
    work = mgr.get_spec_checkpoint_workspace()
    assert work.allocated_bytes == charged
    for batch, width in ((0, 4), (1, 1), (2, 3), (3, 2), (3, 4)):
        if batch * width > tokens:
            with pytest.raises(ValueError, match="setup-allocated"):
                work.for_verify(batch, width)
            continue
        view = work.for_verify(batch, width)
        for original, retiled in zip(work.tensors(), view.tensors()):
            assert original.untyped_storage().data_ptr() == retiled.untyped_storage().data_ptr()
            assert retiled.shape[1:3] == (batch, width)
    assert interface.reserve_speculative_state(max_batch=3, max_verify_width=4,
                                               checkpoint_budget_bytes=tokens * unit) == charged
    with pytest.raises(ValueError, match="reset the manager"):
        interface.reserve_speculative_state(max_batch=3, max_verify_width=4,
                                             checkpoint_budget_bytes=(1 if tokens == 0 else 0) * unit)
    assert interface.checkpoint_budget_bytes == charged


def test_tp8_callable_vocabulary_preserves_all_verify_positions(monkeypatch):
    import torch.distributed as dist
    model = tiny_model(5)
    embedding = model.model.embed_tokens.weight.detach().clone()
    weights = model.lm_head.weight.detach().clone()
    ids = torch.tensor([[0, 4, 9, 23], [7, 12, 16, 21]])
    hidden = torch.randn(2, 4, 8)
    calls = []
    for rank in range(8):
        group = object()
        def reduce(out, *, group):
            calls.append(('embed', group))
            out.copy_(torch.nn.functional.embedding(ids, embedding))
        def gather(out, local, *, group, rank=rank):
            calls.append(('head', group))
            flat = hidden.reshape(-1, 1, 8)
            expected_local = torch.nn.functional.linear(flat, weights[rank * 3:(rank + 1) * 3])
            torch.testing.assert_close(local, expected_local)
            out.copy_(torch.stack([torch.nn.functional.linear(flat, shard) for shard in weights.chunk(8)]))
        monkeypatch.setattr(dist, 'all_reduce', reduce)
        monkeypatch.setattr(dist, 'all_gather_into_tensor', gather)
        model.model.embed_tokens = VocabParallelEmbedding(embedding[rank * 3:(rank + 1) * 3], rank * 3, group)
        model.lm_head = VocabParallelLMHead(weights[rank * 3:(rank + 1) * 3], 24, 8, group)
        # The normal serving head hook selects the final time step. The seam
        # must flatten every query into its own one-token row before the hook.
        handle = model.lm_head.register_forward_pre_hook(lambda module, args: (args[0][:, -1:],))
        interface = model.get_spec_target_interface(kda_state_manager=manager(layers=3))
        assert interface.embed_tokens is model.model.embed_tokens
        torch.testing.assert_close(interface.embed_tokens(ids), torch.nn.functional.embedding(ids, embedding))
        torch.testing.assert_close(interface.lm_head(hidden), torch.nn.functional.linear(hidden, weights))
        assert calls[-2:] == [('embed', group), ('head', group)]
        handle.remove()


def test_checkpoint_budget_rounding_and_failure_are_atomic():
    model, mgr = tiny_model(5), manager(layers=3)
    interface = model.get_spec_target_interface(kda_state_manager=mgr)
    unit = mgr.per_sequence_state_bytes()
    with pytest.raises(ValueError, match="cannot hold one token"):
        interface.reserve_speculative_state(max_batch=2, max_verify_width=4,
                                             checkpoint_budget_bytes=unit - 1)
    assert interface.checkpoint_budget_bytes == 0
    with pytest.raises(RuntimeError, match="allocate"):
        mgr.get_spec_checkpoint_workspace()
    assert interface.reserve_speculative_state(max_batch=2, max_verify_width=4,
                                               checkpoint_budget_bytes=10 * unit + 7) == 8 * unit
    assert mgr.select_speculative_kda_tier(2, 4, checkpoint_budget_bytes=8 * unit) == 'checkpoint'
    assert mgr.select_speculative_kda_tier(3, 3, checkpoint_budget_bytes=8 * unit) == 'readonly_recompute'


@pytest.mark.parametrize("batch,width", [(2, 3), (3, 2), (1, 5)])
def test_retiled_checkpoint_commit_matches_readonly_advance(batch, width):
    model, mgr = tiny_model(5), manager(layers=3, dtype=torch.float32)
    interface = model.get_spec_target_interface(kda_state_manager=mgr)
    interface.reserve_speculative_state(max_batch=3, max_verify_width=3,
                                         checkpoint_budget_bytes=6 * mgr.per_sequence_state_bytes())
    ids = torch.arange(batch * width).reshape(batch, width) % 24
    slots = torch.arange(batch, dtype=torch.int32)
    counts = torch.arange(batch, dtype=torch.int32).clamp(max=width)
    counts[-1] = width
    args = dict(input_ids=ids, slot_indices=slots,
                mla_verify_inputs={3: {}, 4: {}},
                mla_verify_fn=lambda module, hidden, **kwargs: SimpleNamespace(attn_output=hidden * 0.01))
    original = snapshot(mgr)
    checkpoints = interface.verify_multi_token(**args, checkpoint_budget_bytes=interface.checkpoint_budget_bytes)
    checkpoints.commit(counts)
    committed = snapshot(mgr)
    for live, before in zip(pools(mgr), original):
        live.copy_(before)
    readonly = interface.verify_multi_token(**args, checkpoint_budget_bytes=0)
    readonly.commit(counts)
    torch.testing.assert_close(checkpoints.logits, readonly.logits, rtol=0, atol=0)
    for live, expected in zip(pools(mgr), committed):
        torch.testing.assert_close(live, expected, rtol=0, atol=0)
