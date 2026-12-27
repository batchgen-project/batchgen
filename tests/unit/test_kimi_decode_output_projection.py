"""Decode row-projection wiring and strided attention out-absorb."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from batchgen.models.moonshotai.kimi_linear import serving_modules as serving
from batchgen.models.moonshotai.kimi_linear.Parallel_Strategy_Manager import (
    KimiLinearParallelStrategyManager as Strategy,
)


@pytest.mark.parametrize("batch,q_len", [(1, 1), (8, 1), (4, 3)])
def test_finish_writes_token_major_out_absorb(batch, q_len, monkeypatch):
    heads, width, value_dim = 4, 32, 16
    x = torch.randn(batch, q_len, heads, width).bfloat16()
    # The value weights are a slice of kv_b_proj, with a gap between heads.
    w = torch.randn(heads, 2 * value_dim, width).bfloat16()[:, value_dim:]
    ref = torch.einsum("bqhc,hdc->bhqd", x, w).transpose(1, 2).reshape(batch * q_len, -1)
    hidden = torch.randn(batch * q_len, 64).bfloat16()
    mod = SimpleNamespace(o_proj=nn.Linear(64, 64, bias=False).bfloat16(), use_output_gate=True)
    gate = torch.randn_like(hidden)
    bmm = torch.bmm
    writes = []

    def spy(a, b, *, out):
        writes.append(out)
        return bmm(a, b, out=out)

    monkeypatch.setattr(torch, "bmm", spy)
    flat = serving._out_absorb(x, w)
    assert flat.is_contiguous() and flat.data_ptr() == writes[-1].data_ptr()
    torch.testing.assert_close(flat, ref, rtol=0, atol=0)
    got = serving._finish(mod, x, w, hidden, precomputed_gate=gate)
    torch.testing.assert_close(got, mod.o_proj(ref * gate.sigmoid()))


@pytest.mark.parametrize("bias,reduce_output,shard,width,fuse", [
    (False, True, False, 128, True), (True, True, False, 128, False),
    (False, False, False, 128, False), (False, True, True, 128, False),
    (False, True, False, 127, False),
])
def test_kda_projection_skips_exactly_one_collective(
    monkeypatch, bias, reduce_output, shard, width, fuse,
):
    x = torch.randn(2, width).bfloat16()
    mod = SimpleNamespace(
        num_heads=1, head_dim=width, o_proj=nn.Linear(width, 64, bias=bias).bfloat16(),
        _streamed_sp8_output_row_shard=shard,
        _decode_tp_gemm_all_reduce=Mock(side_effect=lambda a, w: (a @ w.T) * 2),
    )
    reduce = Mock(side_effect=lambda module, y: y * 2)
    monkeypatch.setattr(serving, "_reduce_mla_tp_output", reduce)
    monkeypatch.setattr(serving, "_kda_project", lambda *args, **kw: (None,) * 7)
    monkeypatch.setattr(serving, "_kda_fused_decode", lambda *args: x)
    result = serving.kda_decode_serving(
        mod, x.unsqueeze(1), SimpleNamespace(cur_decode_slots=None), reduce_output=reduce_output,
    )
    torch.testing.assert_close(result[:, 0], mod.o_proj(x) * (2 if reduce_output else 1))
    assert mod._decode_tp_gemm_all_reduce.call_count == int(fuse)
    assert reduce.call_count == int(reduce_output and not fuse)


@pytest.mark.parametrize("mode,captures", [("off", [False]), ("graph", [False, True])])
@pytest.mark.parametrize("users,rows", [(480, 512), (512, 512), (768, 768)])
def test_prepare_combine_before_decode_graph_install(mode, captures, users, rows):
    manager = Strategy.__new__(Strategy)
    kv = SimpleNamespace(needs_lse=True, prepare_combine_workspace=Mock())
    manager._decode_kv_shard = kv
    manager._decode_graph_mode = lambda: mode
    manager._decode_graph = Mock()
    manager.engine_config = SimpleNamespace(
        Module_Batching_Config=SimpleNamespace(MoE_decoding_micro_batch_size=users)
    )
    manager.loaded_model_config = SimpleNamespace(num_attention_heads=96, kv_lora_rank=512)
    manager._init_decode_graph()
    assert [c.kwargs["capture"] for c in kv.prepare_combine_workspace.call_args_list] == captures
    for c in kv.prepare_combine_workspace.call_args_list:
        assert c.args == (rows, 96, 512, torch.bfloat16)
