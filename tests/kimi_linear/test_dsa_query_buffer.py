"""Strided query absorption and unreduced DSA outputs, on CPU and CUDA."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.models.moonshotai.kimi_linear import serving_modules as serving
from tests.test_kimi_k31_dsa_decode_graph import (
    PAGE,
    _graph_step,
    _setup,
    _statics,
    dsa_decode,
)
from tests.test_kimi_k31_dsa_decode_graph import (
    refs as refs,
)


@pytest.mark.parametrize("needs_scores, needs_lse", [(False, False), (False, True), (True, True)])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_graph_query_preparation_on_aux_stream(monkeypatch, needs_scores, needs_lse, dtype):
    """Exercise the graph step's actual event ordering with CPU stream mocks."""
    from batchgen.ops.gemm import small_m_bf16
    from batchgen.models.moonshotai.kimi_linear import kv_layout

    lengths = [3, 11]
    module, primary, index, seq_ids, hidden = _setup(lengths, bucket=2)
    statics = _statics(primary, index, seq_ids, lengths, bucket=2)
    assert serving.fuse_dsa_decode_projections(module.bfloat16())
    primary.blocked = primary.blocked.to(dtype)
    module.kv_shard.needs_scores = needs_scores
    module.kv_shard.needs_lse = needs_lse
    main, aux = Mock(), Mock()
    module._dsa_aux_stream = aux
    module._dsa_ev_qa, module._dsa_ev_kv = Mock(), Mock()
    active, recorded, packed = main, [], []

    @contextmanager
    def on_stream(stream):
        nonlocal active
        before, active = active, stream
        yield
        active = before

    def absorb(mod, q):
        assert active is aux
        module._dsa_ev_qa.record.assert_called_once_with(main)
        aux.wait_event.assert_called_once_with(module._dsa_ev_qa)
        return serving._absorb(mod, q)

    def fused_concat_cast(nope, pe):
        assert active is aux
        packed.append(torch.cat([nope, pe], dim=-1).float().clamp(-448, 448).to(dtype))
        return packed[-1]

    def score(**kwargs):
        assert active is main
        module._dsa_ev_kv.record.assert_called_once_with(aux)
        main.wait_event.assert_called_once_with(module._dsa_ev_kv)
        # Scoring only waits for KV, not the independent query on aux.
        main.wait_stream.assert_not_called()
        assert bool(packed) == (dtype == torch.float8_e4m3fn)
        assert ("top_k_scores" in kwargs) == needs_scores
        kwargs["top_k_indices"].zero_()

    def attend(mod, pe, nope, *args, **kwargs):
        assert active is main
        main.wait_stream.assert_called_once_with(aux)
        query = kwargs["precomputed_query"]
        if dtype == torch.float8_e4m3fn:
            assert len(packed) == 1 and query.data_ptr() == packed[0].data_ptr()
            expected = torch.cat([nope, pe], dim=-1).float().clamp(-448, 448).to(dtype)
            assert query.is_contiguous() and torch.equal(query.view(torch.uint8), expected.view(torch.uint8))
            assert any(t is query and stream is main for t, stream in recorded)
            assert kwargs["precomputed_q_pe"] is kwargs["precomputed_q_nope"] is None
        else:
            assert query is None and not packed
        return nope

    monkeypatch.setattr(torch.cuda, "stream", on_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: main)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, stream: recorded.append((t, stream)))
    monkeypatch.setattr(small_m_bf16, "small_m_bf16_linear", torch.nn.functional.linear)
    monkeypatch.setitem(sys.modules, "batchgen_kernels.attention.dsa.fast_topk_cuda", SimpleNamespace(
        has_dsa_pdl_helpers=lambda: False, strided_rmsnorm_bf16_pdl=None, fuse_q_fp8_head_gates_pdl=None,
    ))
    monkeypatch.setattr(module.q_a_layernorm, "forward", lambda x: x)
    monkeypatch.setattr(module.kv_a_layernorm, "forward", lambda x: x)
    monkeypatch.setattr(kv_layout, "rmsnorm_pack_fp8_kv_and_write_paged_triton", Mock())
    monkeypatch.setattr(kv_layout, "fuse_q_fp8_and_head_gates_triton", Mock())
    monkeypatch.setattr(dsa_decode, "write_index_keys_into", Mock(return_value=(None, None)))
    monkeypatch.setattr(dsa_decode, "_latent_token_writer", Mock())
    monkeypatch.setattr(dsa_decode, "_absorb", absorb)
    monkeypatch.setattr(dsa_decode, "concat_and_cast_q_fp8_triton", fused_concat_cast)
    monkeypatch.setattr(dsa_decode, "_paged_scorer_out", lambda: score)
    monkeypatch.setattr(dsa_decode, "sparse_mla_attention", attend)
    monkeypatch.setattr(dsa_decode, "_finish", lambda mod, out, weights, rows, **kw: rows)
    _graph_step(module, primary, index, statics, hidden.bfloat16())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batch", [1, 8, 32])
@pytest.mark.parametrize("cached_weight", [False, True])
@torch.inference_mode()
def test_absorb_into_strided_bf16_query_matches_einsum(device, dtype, batch, cached_weight):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(311)
    heads, nope, latent, rope, value = 8, 128, 512, 64, 128
    module = SimpleNamespace(
        qk_nope_head_dim=nope, kv_lora_rank=latent, v_head_dim=value,
        kv_b_proj=torch.nn.Linear(latent, heads * (nope + value), bias=False,
                                  dtype=dtype, device=device),
    )
    if cached_weight:
        module._dcp_w_uk = torch.randn(heads, nope, latent, dtype=dtype, device=device)
    q = torch.randn(batch, heads, nope + rope, device=device, dtype=dtype)
    q_nope, q_pe = q.split((nope, rope), dim=-1)
    expected, out_weight = serving._absorb(module, q_nope)
    buf = torch.empty(batch, 1, heads, latent + rope, dtype=torch.bfloat16, device=device)
    target = buf[:, 0, :, :latent]
    assert target.transpose(0, 1).stride() == (latent + rope, heads * (latent + rope), 1)
    actual, actual_weight = serving._absorb(module, q_nope, out=target)
    buf[..., latent:].copy_(q_pe.unsqueeze(1))
    assert actual is target and torch.equal(actual_weight, out_weight)
    assert torch.equal(buf, torch.cat((expected[:, None], q_pe[:, None]), dim=-1).bfloat16())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_packed_graph_query_has_no_cat_and_reduce_output_is_optional(refs, monkeypatch, dtype):
    from tests import test_kimi_k31_dsa_decode as reference

    config = reference._config()
    config.kv_lora_rank, config.qk_rope_head_dim = 512, 64
    monkeypatch.setattr(reference, "_config", lambda: config)
    module, primary, aux, seq_ids, hidden = _setup([3, 11], 2)
    module.to(dtype=dtype)
    hidden = hidden.to(dtype)
    primary.blocked = torch.zeros(*primary.blocked.shape[:-1], 656, dtype=torch.uint8)
    statics = _statics(primary, aux, seq_ids, [3, 11], 2)
    queries, cats, reductions = [], [], []
    original_absorb, original_cat = serving._absorb, torch.cat
    absorbed = []

    def absorb(mod, q, **kwargs):
        expected, _ = original_absorb(mod, q)
        result = original_absorb(mod, q, **kwargs)
        assert kwargs["out"].stride(-1) == 1
        assert torch.equal(result[0], expected.bfloat16())
        absorbed.append(result[0].clone())
        return result

    def cat(values, *args, **kwargs):
        cats.append(tuple(value.ndim for value in values))
        return original_cat(values, *args, **kwargs)

    def reader(query, *args, **kwargs):
        queries.append(query.clone())
        return query[..., :module.kv_lora_rank].to(dtype), None

    def reduce(mod, output):
        reductions.append(output.clone())
        return output * 8

    monkeypatch.setattr(dsa_decode, "_absorb", absorb)
    monkeypatch.setattr(dsa_decode, "decode_packed_primary_kv", reader)
    monkeypatch.setattr(serving, "_reduce_mla_tp_output", reduce)
    monkeypatch.setattr(torch, "cat", cat)
    args = dict(
        layer_idx=1, page_table=statics.page_table, slot_indices=statics.slot_indices,
        write_slot_indices=statics.write_slot_indices, token_indices=statics.token_indices,
        cache_seqlens=statics.cache_seqlens, num_valid_tokens=statics.num_valid_tokens,
        page_size_tokens=PAGE, blocked_k=primary.blocked, aux_blocked_k=aux.blocked,
        aux_page_table=statics.aux_page_table, aux_page_size=PAGE,
        max_seqlen=statics.aux_page_table.shape[1] * PAGE,
    )
    partial = dsa_decode.dsa_decode_graph_safe(module, hidden, reduce_output=False, **args)
    assert not reductions
    reduced = dsa_decode.dsa_decode_graph_safe(module, hidden, **args)
    assert len(reductions) == 1
    assert torch.equal(reduced.attn_output, partial.attn_output * 8)
    assert torch.equal(partial.k_tensor, reduced.k_tensor)
    assert torch.equal(partial.index_k_fp8.view(torch.uint8), reduced.index_k_fp8.view(torch.uint8))
    assert (4, 4) not in cats
    assert torch.equal(queries[0][..., :module.kv_lora_rank], absorbed[0][:, None])


def test_q_concat_cast_rejects_bad_inputs():
    from batchgen.models.moonshotai.kimi_linear.kv_layout import (
        concat_and_cast_q_fp8_triton,
    )

    nope = torch.zeros(2, 3, 8, dtype=torch.bfloat16)
    pe = torch.zeros(2, 3, 4, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="BF16"):
        concat_and_cast_q_fp8_triton(nope.float(), pe)
    with pytest.raises(ValueError, match="q_nope"):
        concat_and_cast_q_fp8_triton(nope, pe[:, :2])
    with pytest.raises(ValueError, match="inner stride one"):
        concat_and_cast_q_fp8_triton(nope.transpose(1, 2).contiguous().transpose(1, 2), pe[..., ::2])
    with pytest.raises(ValueError, match="output"):
        concat_and_cast_q_fp8_triton(nope, pe, out=torch.empty(2, 3, 12, dtype=torch.bfloat16))


@pytest.mark.parametrize("batch", [1, 7, 32])
@torch.inference_mode()
def test_q_concat_cast_matches_cat_then_cast_on_cuda(batch):
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from batchgen.models.moonshotai.kimi_linear.kv_layout import (
        concat_and_cast_q_fp8_triton,
    )

    torch.manual_seed(5)
    heads, lora, nope_dim, rope = 8, 512, 128, 64
    absorbed = (torch.randn(batch, heads, lora, device="cuda") * 40).bfloat16()
    q = (torch.randn(batch, heads, nope_dim + rope, device="cuda") * 40).bfloat16()
    q_pe = q[..., nope_dim:]
    expected = torch.cat([absorbed, q_pe], dim=-1).float().clamp(-448, 448).to(torch.float8_e4m3fn)
    actual = concat_and_cast_q_fp8_triton(absorbed, q_pe)
    assert actual.dtype == torch.float8_e4m3fn and actual.shape == (batch, heads, lora + rope)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    out = torch.empty(batch, 1, heads, lora + rope, dtype=torch.float8_e4m3fn, device="cuda")
    assert concat_and_cast_q_fp8_triton(absorbed, q_pe, out=out[:, 0]).data_ptr() == out.data_ptr()
    assert torch.equal(out[:, 0].view(torch.uint8), expected.view(torch.uint8))
