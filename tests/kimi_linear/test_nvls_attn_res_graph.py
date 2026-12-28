"""CPU execution of fused collective seams and the complete residual lifetime."""

from types import SimpleNamespace

import pytest
import torch

from batchgen.models.moonshotai.kimi_linear import cuda_graph_segments as spans
from batchgen.models.moonshotai.kimi_linear.block_residual import (
    _apply_attn_res_eager,
    apply_attn_res_rmsnorm_nvls,
)
from batchgen.models.moonshotai.kimi_linear.whole_model_cuda_graph_segments import (
    KimiLinearWholeModelSegment,
)
from batchgen_kernels.moe.mxfp4_decode import MoeNvlinkIpcWorkspace


class Norm(torch.nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(hidden).bfloat16() * 0.05 + 1, requires_grad=False)
        self.variance_epsilon = 1e-6

    def forward(self, value):
        x = value.float()
        return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.variance_epsilon)
                * self.weight.float()).to(value.dtype)


class ReferenceIpc:
    has_nvls_multicast = True

    def __init__(self, trace):
        self.trace = trace

    def _finish(self, value, prefix, bank, cw, weight, res_eps, norm_eps, out,
                prefix_out=None, write_prefix_out=True):
        assert cw.dtype == torch.float32
        updated = value if prefix is None else prefix + value
        rows = torch.cat((bank, updated[:, None]), dim=1).float()
        scores = (rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + res_eps)
                  * cw).sum(-1)
        mixed = (scores.softmax(-1).unsqueeze(1) @ rows).squeeze(1).bfloat16().float()
        out.copy_((mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + norm_eps)
                   * weight.float()).bfloat16())
        if write_prefix_out:
            if prefix_out is None:
                prefix_out = torch.empty_like(updated)
            prefix_out.copy_(updated)
        return out, prefix_out if write_prefix_out else None

    def ar_attn_res_rmsnorm(self, partial, prefix, bank, *args, **kwargs):
        self.trace.append(("ar", bank.shape[1], prefix is None))
        return self._finish((partial.float() * 8).bfloat16(), prefix, bank, *args, **kwargs)

    def all_reduce_bf16(self, partial, out, max_ctas=0):
        assert partial.ndim == out.ndim == 2 and partial.shape == out.shape
        assert partial.dtype == out.dtype == torch.bfloat16
        assert partial.is_contiguous() and out.is_contiguous()
        assert partial.data_ptr() != out.data_ptr() and max_ctas == 0
        self.trace.append(("attention_ar",))
        out.copy_((partial.float() * 8).bfloat16())
        return out

    def allgather_add_attn_res_rmsnorm(self, local, addend, prefix, bank, *args, **kwargs):
        target = kwargs.get("prefix_out")
        self.trace.append(("ag", bank.shape[1], kwargs.get("write_prefix_out", True),
                           target.stride(0) if target is not None else None))
        return self._finish(local.repeat(1, 8) + addend, prefix, bank, *args, **kwargs)


def make_layer(idx, hidden):
    return SimpleNamespace(
        layer_idx=idx, attn_res_block_size=12,
        input_layernorm=Norm(hidden), post_attention_layernorm=Norm(hidden),
        self_attention_res_proj=torch.nn.Linear(hidden, 1, bias=False, dtype=torch.bfloat16),
        self_attention_res_norm=Norm(hidden),
        mlp_res_proj=torch.nn.Linear(hidden, 1, bias=False, dtype=torch.bfloat16),
        mlp_res_norm=Norm(hidden),
        mlp=torch.nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16),
    )


@pytest.mark.parametrize("nb", range(1, 9))
@pytest.mark.parametrize("boundary", [False, True])
@pytest.mark.parametrize("batch", [1, 3])
@torch.inference_mode()
def test_span_fuses_pending_gather_and_attention_with_strided_bank(nb, boundary, batch):
    torch.manual_seed(45)
    hidden = 64
    before = nb - int(boundary)
    idx = before * 12 if boundary else before * 12 + 1
    layer = make_layer(idx, hidden)
    bank = torch.randn(batch, 9, hidden).bfloat16()
    original = bank.clone()
    prefix = torch.randn(batch, 1, hidden).bfloat16()
    partial = torch.randn(batch, 1, hidden).bfloat16() * 0.125
    up = torch.randn(batch, hidden // 8).bfloat16()
    shared = torch.randn(batch, hidden).bfloat16()
    trace = []
    ipc = ReferenceIpc(trace)
    seg = object.__new__(spans.KimiLinearSpanSegment)
    seg.layer, seg.fold_ffn, seg.use_block_residual = layer, idx == 0, True
    seg._buf = SimpleNamespace(block_residual=bank)
    seg.num_blocks_before, seg.num_blocks_after = before, nb
    seen = []

    def attention(x, *args, reduce_output=True, **kwargs):
        seen.append((x.clone(), reduce_output))
        return partial, {}

    seg._graph_attention = attention
    pending = (up, shared, ipc) if before else None
    out = seg.forward(prefix, pending_ag_add=pending, attn_reduce_ipc=ipc, attn_ar_ipc=ipc)
    assert all(event[0] != "attention_ar" for event in trace)
    entry = prefix[:, 0] + (up.repeat(1, 8) + shared) if before else prefix[:, 0]
    expected_input = (_apply_attn_res_eager(entry, original[:, :before],
                       layer.self_attention_res_proj, layer.self_attention_res_norm)
                      if before else entry)
    torch.testing.assert_close(seen[0][0][:, 0], layer.input_layernorm(expected_input), rtol=0, atol=0)
    assert seen[0][1] is False
    if boundary:
        assert torch.equal(bank[:, before], entry)
        active = torch.cat((original[:, :before], entry[:, None]), dim=1)
        updated = (partial[:, 0].float() * 8).bfloat16()
    else:
        active = original[:, :before]
        updated = entry + (partial[:, 0].float() * 8).bfloat16()
    expected_norm = layer.post_attention_layernorm(_apply_attn_res_eager(
        updated, active, layer.mlp_res_proj, layer.mlp_res_norm))
    if idx == 0:
        expected = updated[:, None] + layer.mlp(expected_norm[:, None])
        assert torch.equal(out["hidden"], expected)
    else:
        assert torch.equal(out["residual"][:, 0], updated)
        assert torch.equal(out["normed"][:, 0], expected_norm)
    assert trace[-1] == ("ar", nb, boundary)
    if before:
        assert trace[0] == ("ag", before, True, 9 * hidden if boundary else None)
    assert torch.equal(bank[:, nb:], original[:, nb:])


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16, 17, 24, 32, 64, 96, 128, 160, 192, 256, 320, 360, 512])
@pytest.mark.parametrize("layers", [1, 93])
@torch.inference_mode()
def test_whole_model_dispatches_separate_attention_ar_only_for_small_batches(batch, layers):
    torch.manual_seed(22)
    hidden = 64
    trace = []
    ipc = ReferenceIpc(trace)
    bank = torch.zeros(batch, 8, hidden, dtype=torch.bfloat16)
    model = SimpleNamespace(
        embed_tokens=torch.nn.Embedding(32, hidden, dtype=torch.bfloat16),
        use_attn_residuals=True, norm=Norm(hidden),
        output_attn_res_proj=torch.nn.Linear(hidden, 1, bias=False, dtype=torch.bfloat16),
        output_attn_res_norm=Norm(hidden),
    )
    whole = object.__new__(KimiLinearWholeModelSegment)
    whole.model, whole.hidden_size = SimpleNamespace(model=model), hidden
    whole._replicated_single_node = True
    whole._primary_kv_dtype = torch.uint8
    whole._get_kda_cu_seqlens = lambda _: None
    whole._build_mqa_prologue = lambda _: None
    whole._kv_key_buffer = None
    whole._index_key_position = {}
    whole.layer_segments, whole.moe_segments = [], {}
    whole.statics = {batch: SimpleNamespace(block_residual=bank)}
    for idx in range(layers):
        seg = object.__new__(spans.KimiLinearSpanSegment)
        seg.layer, seg.fold_ffn, seg.use_block_residual = make_layer(idx, hidden), idx == 0, True
        seg.is_kda = idx % 4 != 0
        seg._buf = SimpleNamespace(block_residual=bank)
        seg.num_blocks_before = idx // 12 + int(idx % 12 != 0)
        seg.num_blocks_after = idx // 12 + 1

        def attention(x, *args, reduce_output=True, **kwargs):
            trace.append(("attention", reduce_output))
            partial = x * 0.03125
            return (partial.float() * 8).bfloat16() if reduce_output else partial, {}

        seg._graph_attention = attention
        whole.layer_segments.append(seg)
        if idx:
            def moe_forward(*, padded, local, num_valid_tokens, defer_output_gather=False):
                trace.append(("moe", defer_output_gather))
                up = padded[:, :hidden // 8].contiguous() * 0.0625
                shared = padded * 0.015625
                if defer_output_gather:
                    return {"up_local": up, "shared_ar_out": shared}
                return {"moe_output": up.repeat(1, 8) + shared}
            whole.moe_segments[idx] = SimpleNamespace(
                moe_ipc=ipc, latent_sharded=True, forward=moe_forward,
            )
    output = whole.forward(input_ids=torch.arange(batch).remainder(32)[:, None], num_valid_tokens=torch.tensor([batch]))
    assert torch.isfinite(output["hidden_states"]).all()
    kinds = [event[0] for event in trace]
    # FlashInfer mixed_comm beats NVLS AllReduce across all attention decode
    # bucket sizes, so the separate NVLS attention all-reduce and fused
    # ar/ag residual collectives are never requested.
    use_ar = False
    expected = ["attention", "attention_ar"] if use_ar else ["attention"]
    for _ in range(1, layers):
        expected.extend(
            ["attention", "attention_ar", "moe"] if use_ar else ["attention", "moe"]
        )
    assert kinds == expected
    assert all(event[0] not in ("ar", "ag") for event in trace)
    assert all(event[1] == (not use_ar) for event in trace if event[0] == "attention")
    assert all(event[1] is False for event in trace if event[0] == "moe")
    ipc.has_nvls_multicast = False
    bank.zero_()
    trace.clear()
    reference = whole.forward(input_ids=torch.arange(batch).remainder(32)[:, None], num_valid_tokens=torch.tensor([batch]))
    assert all(event[0] not in ("attention_ar", "ar") for event in trace)
    assert all(event[1] for event in trace if event[0] == "attention")
    torch.testing.assert_close(output["hidden_states"], reference["hidden_states"], rtol=0, atol=0)


@pytest.mark.parametrize("operation", ["ar_attn_res_rmsnorm", "allgather_add_attn_res_rmsnorm"])
@pytest.mark.parametrize("write", [False, True])
def test_python_workspace_preserves_optional_output_contract(operation, write):
    from unittest.mock import Mock

    ws = object.__new__(MoeNvlinkIpcWorkspace)
    ws._native = Mock()
    out = torch.empty(2, 64, dtype=torch.bfloat16)
    bank = torch.empty(2, 9, 64, dtype=torch.bfloat16)
    target = bank[:, 8]
    inputs = [torch.empty_like(out)] if operation.startswith("ar_") else [torch.empty(2, 8), out]
    got, prefix = getattr(ws, operation)(
        *inputs, None, bank[:, :8], torch.ones(64), torch.ones(64, dtype=torch.bfloat16),
        1e-6, 1e-6, out, prefix_out=target, write_prefix_out=write,
    )
    assert got is out and prefix is (target if write else None)
    native_args = getattr(ws._native, operation).call_args.args
    assert native_args[-2] is target and native_args[-1] is write
    ws._native = None


def test_nvls_score_weight_is_not_silently_downcast():
    layer = make_layer(1, 64)
    layer.mlp_res_norm._attn_res_score_weight_fp32 = torch.ones(64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="FP32"):
        apply_attn_res_rmsnorm_nvls(
            None, (), None, torch.empty(2, 1, 64, dtype=torch.bfloat16),
            layer.mlp_res_proj, layer.mlp_res_norm, layer.post_attention_layernorm,
        )


def test_nvls_attn_res_allows_idle_output_block_residual_pre_hook():
    from batchgen.models.moonshotai.kimi_linear.block_residual import (
        BlockResidualCarrier,
        make_output_block_residual_pre_hook,
    )

    layer = make_layer(1, 64)
    norm = layer.post_attention_layernorm
    out_model = SimpleNamespace(
        output_attn_res_proj=layer.mlp_res_proj,
        output_attn_res_norm=layer.mlp_res_norm,
    )
    BlockResidualCarrier.reset()
    handle = norm.register_forward_pre_hook(make_output_block_residual_pre_hook(out_model))
    calls = []

    def fake_collective(*args, **kwargs):
        calls.append((args, kwargs))
        return args[-1], None

    try:
        out, _ = apply_attn_res_rmsnorm_nvls(
            fake_collective, (torch.empty(2, 64, dtype=torch.bfloat16),), None,
            torch.empty(2, 1, 64, dtype=torch.bfloat16),
            layer.mlp_res_proj, layer.mlp_res_norm, norm,
            write_prefix_out=False,
        )
        assert out.shape == (2, 64) and len(calls) == 1

        # A non-empty carrier or any unrelated pre-hook must still be rejected.
        BlockResidualCarrier.stash(0, torch.empty(2, 1, 64, dtype=torch.bfloat16))
        with pytest.raises(ValueError, match="RMSNorm weights and epsilon"):
            apply_attn_res_rmsnorm_nvls(
                fake_collective, (torch.empty(2, 64, dtype=torch.bfloat16),), None,
                torch.empty(2, 1, 64, dtype=torch.bfloat16),
                layer.mlp_res_proj, layer.mlp_res_norm, norm,
            )
        BlockResidualCarrier.reset()
        extra = norm.register_forward_pre_hook(lambda m, a: a)
        try:
            with pytest.raises(ValueError, match="RMSNorm weights and epsilon"):
                apply_attn_res_rmsnorm_nvls(
                    fake_collective, (torch.empty(2, 64, dtype=torch.bfloat16),), None,
                    torch.empty(2, 1, 64, dtype=torch.bfloat16),
                    layer.mlp_res_proj, layer.mlp_res_norm, norm,
                )
        finally:
            extra.remove()
    finally:
        handle.remove()
        BlockResidualCarrier.reset()


@pytest.mark.parametrize("kind", ["kda", "dsa", "mla"])
def test_graph_attention_forwards_unreduced_output_request(monkeypatch, kind):
    seg = object.__new__(spans.KimiLinearSpanSegment)
    seg.is_kda, seg.is_dsa = kind == "kda", kind == "dsa"
    seg.attn = object()
    seg.layer_idx, seg.page_size_tokens = 1, 4
    seg.aux_page_size_tokens, seg.max_aux_context = 4, 16
    seg.kda_state = object()
    seg._buf = SimpleNamespace(**{name: None for name in (
        "kda_output", "page_table", "slot_indices", "write_slot_indices",
        "token_indices", "cache_seqlens", "num_valid_tokens", "aux_page_table", "kv_step",
    )})
    x = torch.randn(2, 1, 64)
    calls = []

    def check(attn, normed, *args, **kwargs):
        assert attn is seg.attn and normed is x
        calls.append(kwargs.get("reduce_output", True))
        if kind == "kda":
            return x
        if kind == "dsa":
            return SimpleNamespace(attn_output=x, k_tensor=None, index_k_fp8=None, index_scales=None)
        return x, None

    if kind == "kda":
        monkeypatch.setattr(spans, "kda_decode_serving", check)
    elif kind == "dsa":
        monkeypatch.setattr(spans, "dsa_decode_graph_safe", check)
        manager = SimpleNamespace(get_layer_kv_cache=lambda _: (None, None))
        phase_state = spans.AttnWrapperBase.current_phase_state()
        monkeypatch.setattr(phase_state, "gpu_paged_kv_manager", manager)
        monkeypatch.setattr(phase_state, "gpu_paged_kv_manager_aux", manager)
    else:
        monkeypatch.setattr(spans, "_mla_decode_graph_safe", check)
    assert seg._graph_attention(x, reduce_output=False)[0] is x
    assert seg._graph_attention(x)[0] is x
    assert calls == [False, True]

    # Exercise forward through the real KDA/DSA/MLA dispatch and plain layer
    # body: only the attention contribution is reduced, before residual add.
    x = x.bfloat16()
    original = x.clone()
    seg.layer = SimpleNamespace(
        input_layernorm=torch.nn.Identity(), post_attention_layernorm=torch.nn.Identity(),
    )
    seg.fold_ffn, seg.use_block_residual = False, False
    trace = []
    result = seg.forward(x, attn_ar_ipc=ReferenceIpc(trace))
    assert calls[-1] is False and trace == [("attention_ar",)]
    assert result["residual"].shape == x.shape == (2, 1, 64)
    assert torch.equal(result["residual"], original + (original.float() * 8).bfloat16())
    assert torch.equal(x, original)
    expected_extras = set() if kind == "kda" else (
        {"k_tensor", "index_k", "index_scales"} if kind == "dsa" else {"k_tensor"}
    )
    assert set(result) == {"normed", "residual"} | expected_extras
