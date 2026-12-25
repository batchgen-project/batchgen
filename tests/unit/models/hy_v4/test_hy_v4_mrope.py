"""CPU coverage of shared MLA/DSA rotations and physical cache addressing."""

import sys
from types import SimpleNamespace

import pytest
import torch

from batchgen.models.hy.hy_v4.model import (
    HyV4IndexerProjections,
    HyV4MLA,
    HyV4RotaryEmbedding,
)
from batchgen.models.hy.hy_v4.rotary import mrope_cos_sin
from batchgen.models.hy.hy_v4.serving_attn import prefill_cos_sin, project_mla_2d
from batchgen.models.hy.hy_v4.serving_indexer import (
    compute_prefill_index_keys_bf16,
    project_index_q_and_gates,
    write_decode_index_keys_fp8,
)

from .test_hy_v4_config import _tiny_cfg


def test_mrope_pair_order_and_validation():
    rotary = HyV4RotaryEmbedding(64, 128)
    axes = torch.tensor([[0, 1, 2], [0, 3, 4], [0, 5, 6]])
    cos, sin = mrope_cos_sin(axes, rotary.inv_freq)
    pairs = [0, 1, 2] * 10 + [0, 0]
    expected = axes[pairs].T.float() / (1e7 ** (torch.arange(32) / 32))
    torch.testing.assert_close(cos, expected.cos())
    torch.testing.assert_close(sin, expected.sin())
    with pytest.raises(ValueError, match="integer positions"):
        mrope_cos_sin(axes.float(), rotary.inv_freq)
    with pytest.raises(ValueError, match="32 frequencies"):
        mrope_cos_sin(axes, rotary.inv_freq[:16])
    with pytest.raises(ValueError, match="packed prefill"):
        prefill_cos_sin(rotary, torch.arange(4), 128, rope_positions=axes)


@torch.no_grad()
def test_mla_and_dsa_continue_at_shifted_decode_positions(monkeypatch):
    cfg = _tiny_cfg()
    cfg.qk_rope_head_dim = 64
    cfg.index_n_heads = 2
    attn = HyV4MLA(cfg, 0)
    indexer = HyV4IndexerProjections(cfg)
    rotary = HyV4RotaryEmbedding(64, 128)
    hidden = torch.randn(6, cfg.hidden_size)
    monkeypatch.setitem(
        sys.modules, "batchgen_kernels.attention.dsa.fused_indexer_score",
        SimpleNamespace(compute_head_gates=lambda *args: None),
    )

    def project(x, cos, sin):
        latent, _, q, kv = project_mla_2d(attn, x, cos, sin)
        iq, _ = project_index_q_and_gates(indexer, latent, x, cos, sin)
        ik = compute_prefill_index_keys_bf16(indexer, x, cos, sin)
        return q, kv, iq, ik

    # A merged 2x2 image followed by two text tokens.
    physical = torch.arange(6)
    axes = torch.tensor([[0, 0, 0, 0, 2, 3],
                         [0, 0, 1, 1, 2, 3],
                         [0, 1, 0, 1, 2, 3]])
    tables = prefill_cos_sin(rotary, physical, 128, rope_positions=axes)
    full = project(hidden, *tables)
    delta = -2
    decoded = project(hidden[4:], *prefill_cos_sin(rotary, physical[4:] + delta, 128))
    unshifted = project(hidden, *prefill_cos_sin(rotary, physical, 128))
    for actual, expected, text in zip(decoded, full, unshifted):
        torch.testing.assert_close(actual, expected[4:])
        assert not torch.equal(expected[1:4], text[1:4])
        assert not torch.equal(actual, text[4:])


def test_fused_index_key_write_separates_rotation_from_page_offset(monkeypatch):
    calls = {}
    monkeypatch.setitem(
        sys.modules, "batchgen_kernels.attention.dsa.indexer.indexer_k_norm_rope_write_fp8",
        SimpleNamespace(fused_indexer_k_norm_rope_write_fp8=calls.update),
    )
    cfg = _tiny_cfg()
    physical = torch.tensor([17, 27])
    shifted = torch.tensor([13, 27])
    write_decode_index_keys_fp8(
        HyV4IndexerProjections(cfg), torch.randn(2, cfg.hidden_size),
        cos_cache=torch.empty(32, 32), sin_cache=torch.empty(32, 32),
        positions=physical, rope_positions=shifted,
        aux_blocked_k=torch.empty(0), aux_page_table=torch.empty(2, 2),
        slot_indices=torch.arange(2), page_size=16,
    )
    assert torch.equal(calls["token_indices"], physical)
    assert torch.equal(calls["positions"], shifted)
