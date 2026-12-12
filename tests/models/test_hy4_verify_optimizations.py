"""CPU mathematical parity and mocked CUDA/TP dispatch for HY4 verify work."""
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from batchgen.models.hy.hy_v4 import fused_ops, model as hm, serving_attn as sa
from batchgen.models.hy.hy_v4.tp_weight_sharding import shard_hy4_vocab_tensor
from tests.models.test_hy4_spec_seam import tiny_config, bf16_model


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "_lazy_init", Mock(side_effect=AssertionError("GPU execution forbidden")))
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def fused_pre_norm_reference(x, hc, norm):
    return fused_ops.fused_ihc_pre_rmsnorm(
        x, hc.hc_fn.weight, hc.hc_scale, hc.hc_base, norm.weight,
        magnitude=hc.magnitude, hc_eps=hc.hc_eps,
        ihc_norm_eps=hc.layernorm_epsilon, rms_eps=norm.variance_epsilon,
    )


@pytest.mark.parametrize("shape", [(0, 16), (3, 16), (3, 64), (3, 4, 16)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_layer_body_fused_unfused_rounding_and_post_parity(monkeypatch, shape, dtype):
    torch.manual_seed(222)
    cfg = tiny_config()
    hc1, hc2 = hm.HyV4HCPre(cfg), hm.HyV4HCPre(cfg)
    norm1, norm2 = hm.HyV4RMSNorm(16).to(dtype), hm.HyV4RMSNorm(16).to(dtype)
    x = torch.randn(shape, dtype=dtype)
    args = dict(hc_attn_pre=hc1, hc_mlp_pre=hc2, input_layernorm=norm1,
                post_attention_layernorm=norm2, attn_fn=lambda x: x * .75,
                mlp_fn=lambda x: x * -.5, hc_mult=4, hidden_size=16)
    with torch.no_grad():
        expected = hm.hy4_layer_body(hidden_states=x.clone(), **args)
        fused = Mock(side_effect=fused_pre_norm_reference)
        monkeypatch.setattr(hm, "_hy4_pre_norm", fused)
        actual = hm.hy4_layer_body(hidden_states=x.clone(), **args)
    assert fused.call_count == 2
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype,eligible", [(torch.bfloat16, True), (torch.float16, True), (torch.float32, False)])
def test_cuda_fusion_contract_dispatch_without_gpu(monkeypatch, dtype, eligible):
    cfg = tiny_config()
    hc = hm.HyV4HCPre(cfg)
    norm = hm.HyV4RMSNorm(16).to(dtype)
    x = torch.randn(2, 4, 16, dtype=dtype)
    expected = fused_pre_norm_reference(x, hc, norm)
    fused = Mock(return_value=expected)
    monkeypatch.setattr(fused_ops, "fused_ihc_pre_rmsnorm", fused)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    actual = hm._hy4_pre_norm(x, hc, norm)
    assert fused.call_count == int(eligible)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("collapse", [False, True])
def test_verify_forward_runs_both_fusions_per_layer(monkeypatch, collapse):
    torch.manual_seed(42)
    cfg = tiny_config()
    model = bf16_model(cfg)
    # Attention correctness is covered by test_hy4_spec_seam; isolate the layer
    # seam here while retaining actual iHC, norms, MLPs and capture behavior.
    monkeypatch.setattr(sa, "verify_sparse_mla", lambda module, hidden, *a, **kw: hidden * .5)
    contexts = [sa.HyV4VerifyAttentionContext(
        torch.zeros(1, 8, 1, cfg.compressed_kv_dim, dtype=torch.bfloat16),
        torch.zeros(6, 1, dtype=torch.int32), Mock(),
        Mock() if cfg.indexer_types[i] == "full" else None,
    ) for i in range(cfg.num_hidden_layers)]
    args = dict(prefix_lengths=torch.tensor([1, 2], dtype=torch.int32), attention_contexts=contexts,
                capture_layer_indices=(0, 2), capture_collapse_ihc=collapse)
    ids = torch.arange(6).reshape(2, 3)
    with torch.no_grad():
        expected = model.verify_forward(ids, **args)
        fused = Mock(side_effect=fused_pre_norm_reference)
        monkeypatch.setattr(hm, "_hy4_pre_norm", fused)
        actual = model.verify_forward(ids, **args)
    assert fused.call_count == 2 * cfg.num_hidden_layers
    for key in ("logits", "hidden_states"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    for key in (0, 2):
        torch.testing.assert_close(actual["captured_hidden_states"][key],
                                   expected["captured_hidden_states"][key], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_qkv_gate_matches_unpacked_and_rebinds_views(dtype):
    torch.manual_seed(29)
    cfg = tiny_config()
    module = bf16_model(cfg).model.layers[0].self_attn.to(dtype)
    hidden = torch.randn(5, cfg.hidden_size, dtype=dtype)
    cos, sin = module.rotary_emb(torch.arange(5))
    expected = (*sa.project_mla_2d(module, hidden, cos, sin), module.linear_gate(hidden))
    sa.bind_packed_qkv_gate_weight(module)
    actual = sa.project_mla_2d_with_gate(module, hidden, cos, sin)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    storage = module._w_qkv_gate.untyped_storage()._cdata
    sa.bind_packed_qkv_gate_weight(module)
    assert module._w_qkv_gate.untyped_storage()._cdata == storage
    for weight in (module.q_a_proj.weight, module.kv_a_proj_with_mqa.weight, module.linear_gate.weight):
        assert weight.untyped_storage()._cdata == storage


def test_sparse_decode_forwards_precomputed_gate(monkeypatch):
    cfg = tiny_config()
    module = bf16_model(cfg).model.layers[0].self_attn
    hidden = torch.randn(2, cfg.hidden_size, dtype=torch.bfloat16)
    cos, sin = module.rotary_emb(torch.arange(2))
    sa.bind_packed_qkv_gate_weight(module)
    _, qn, qr, _, gate = sa.project_mla_2d_with_gate(module, hidden, cos, sin)
    latent = torch.randn(2, 1, cfg.num_attention_heads, cfg.kv_lora_rank, dtype=torch.bfloat16)
    lse = torch.randn(2, cfg.num_attention_heads)
    monkeypatch.setattr(sa, "sparse_mla_decode", Mock(return_value=(latent, lse)))
    expected = sa.finish_absorbed_with_sink(module, latent, lse, hidden)
    linear = torch.nn.functional.linear
    def no_separate_gate(x, w, *a, **kw):
        assert w is not module.linear_gate.weight
        return linear(x, w, *a, **kw)
    monkeypatch.setattr(torch.nn.functional, "linear", no_separate_gate)
    actual = sa.decode_sparse_mla(
        module, hidden, qn, qr, torch.empty(1, 8, 1, cfg.compressed_kv_dim, dtype=torch.bfloat16),
        torch.zeros(2, 1, dtype=torch.int32), torch.tensor([1, 2], dtype=torch.int32), None, 8,
        physical_indices=torch.zeros(2, 2, dtype=torch.int32),
        valid_lengths=torch.tensor([1, 2], dtype=torch.int32), gate_logits=gate,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("tp_size,vocab_size", [(1, 13), (2, 13), (4, 5), (4, 16)])
@pytest.mark.parametrize("special", ["random", "ties", "negative", "infinite", "nan"])
@pytest.mark.parametrize("comm_kind", ["distributed", "injected"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_greedy_tp_exact_global_argmax(monkeypatch, tp_size, vocab_size, special, comm_kind, dtype):
    torch.manual_seed(83)
    rows = 3
    # Identity hidden lets the test prescribe exact local logits through W.
    hidden = torch.eye(rows, dtype=dtype)
    weights = torch.randn(vocab_size, rows).to(dtype)
    if special == "ties":
        weights.fill_(2)
    elif special == "negative":
        weights.fill_(-3)  # Zero padding must not win.
    elif special == "infinite":
        weights.fill_(-torch.inf)
    elif special == "nan":
        weights[1::3] = torch.nan
    full = nn.Linear(rows, vocab_size, bias=False)
    full.weight = nn.Parameter(weights)
    expected = hm.project_lm_head(full, hidden, enable_fp32=True).argmax(-1)
    shards = [shard_hy4_vocab_tensor(weights, tp_size, rank, align=4)[0] for rank in range(tp_size)]
    # Construct the two gathered messages from the real local projection;
    # the collective mocks also verify each sending rank's exact message.
    values, indices = [], []
    for rank, shard in enumerate(shards):
        valid = max(0, min(shard.shape[0], vocab_size - rank * shard.shape[0]))
        if valid:
            v, i = torch.mm(hidden.float(), shard[:valid].t().float()).max(-1)
            values.append(v)
            indices.append(i + rank * shard.shape[0])
        else:
            values.append(torch.full((rows,), -torch.inf))
            indices.append(torch.full((rows,), vocab_size, dtype=torch.int64))
    for rank, shard in enumerate(shards):
        head = nn.Linear(rows, shard.shape[0], bias=False)
        head.weight = nn.Parameter(shard)
        head._tp_size, head._tp_rank, head._tp_vocab_size, head._tp_group = tp_size, rank, vocab_size, object()
        calls = []
        def gather(output, local, *, rank=rank, calls=calls, **kwargs):
            assert local.shape == (rows,) and output.shape == (tp_size * rows,)
            messages = values if local.dtype == torch.float32 else indices
            torch.testing.assert_close(local, messages[rank], rtol=0, atol=0, equal_nan=True)
            output.copy_(torch.cat(messages))
            calls.append(local.dtype)
        class Comm:
            def change_state(self, enable):
                assert enable
                return nullcontext()
            all_gather = staticmethod(gather)
        monkeypatch.setattr(hm.dist, "all_gather_into_tensor", gather)
        actual = hm.project_lm_head_greedy(head, hidden, enable_fp32=True,
                                         tp_comm=Comm() if comm_kind == "injected" else None)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert calls == ([torch.float32, torch.int64] if tp_size > 1 else [])


def test_greedy_empty_batch_and_interface():
    cfg = tiny_config()
    model = bf16_model(cfg)
    head = model.lm_head
    head._tp_size, head._tp_rank, head._tp_vocab_size = 2, 0, cfg.vocab_size
    hidden = torch.empty(0, 2, cfg.hidden_size, dtype=torch.bfloat16)
    result = model.get_spec_target_interface()["greedy_lm_head"](hidden)
    assert result.shape == (0, 2) and result.dtype == torch.int64


@pytest.mark.parametrize("weight", [
    [-torch.inf] * 5,
    [-1., torch.inf, 0., torch.inf, -2.],
    [-1., 3., 0., 3., 2.],
    [-1., torch.nan, 0., torch.nan, 2.],
])
def test_greedy_nonfinite_and_cross_shard_ties_without_matmul_zero_products(monkeypatch, weight):
    hidden = torch.ones(2, 1)
    w = torch.tensor(weight)[:, None]
    expected = (hidden @ w.t()).argmax(-1)
    shards = [shard_hy4_vocab_tensor(w, 4, r, align=2)[0] for r in range(4)]
    values, ids = [], []
    for rank, shard in enumerate(shards):
        valid = max(0, min(2, 5 - rank * 2))
        if valid:
            v, i = (hidden @ shard[:valid].t()).max(-1)
            values.append(v)
            ids.append(i + rank * 2)
        else:
            values.append(torch.full((2,), -torch.inf))
            ids.append(torch.full((2,), 5, dtype=torch.int64))
    def gather(out, local, **kw):
        out.copy_(torch.cat(values if local.dtype == torch.float32 else ids))
    monkeypatch.setattr(hm.dist, "all_gather_into_tensor", gather)
    for rank, shard in enumerate(shards):
        head = nn.Linear(1, 2, bias=False)
        head.weight = nn.Parameter(shard)
        head._tp_size, head._tp_rank, head._tp_vocab_size, head._tp_group = 4, rank, 5, None
        torch.testing.assert_close(hm.project_lm_head_greedy(head, hidden, enable_fp32=True),
                                   expected, rtol=0, atol=0)


@pytest.mark.parametrize("fault", ["carrier_shape", "weight_shape", "weight_dtype", "weight_device"])
def test_fused_ihc_contract_rejects_invalid_metadata(fault):
    x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    w = torch.randn(8, 64)
    scale, base, norm = torch.ones(2), torch.zeros(8), torch.ones(16)
    if fault == "carrier_shape":
        x = x.flatten(1)
    elif fault == "weight_shape":
        w = w[:7]
    elif fault == "weight_dtype":
        scale = scale.bfloat16()
    else:
        norm = torch.empty(16, device="meta")
    with pytest.raises(ValueError):
        fused_ops.fused_ihc_pre_rmsnorm(x, w, scale, base, norm,
            magnitude=2., hc_eps=1e-6, ihc_norm_eps=1e-5, rms_eps=1e-5)
