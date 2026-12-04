"""CPU checks for the HY4 decoder layer's attention return contract."""

import pytest
import torch
from torch import nn

from batchgen.models.hy.hy_v4.model import (
    HyV4DecoderLayer,
    HyV4IndexerProjections,
    HyV4RotaryEmbedding,
)
from batchgen.models.hy.hy_v4.wrappers import HyV4AttnWrapper

from .test_hy_v4_config import _tiny_cfg


@pytest.fixture
def decoder_layer():
    cfg = _tiny_cfg()
    cfg.num_hidden_layers = 2
    cfg.indexer_types = cfg.indexer_types[:cfg.num_hidden_layers]
    cfg.layer_types = cfg.layer_types[:cfg.num_hidden_layers]
    cfg.first_k_dense_replace = 1
    cfg.n_routed_experts = cfg.num_local_experts = 2
    cfg.num_experts_per_tok = 1
    cfg.intermediate_size = cfg.moe_intermediate_size = 8
    cfg.index_n_heads = 3
    cfg.index_head_dim = 8
    cfg.quantization = "bf16"
    layer = HyV4DecoderLayer(cfg, layer_idx=0).eval()
    # iHC and rotary frequencies use fp32 with bf16 hidden states.
    layer.self_attn.bfloat16()
    layer.mlp.bfloat16()
    layer.self_attn.rotary_emb = HyV4RotaryEmbedding(
        cfg.qk_rope_head_dim, cfg.max_position_embeddings, base=cfg.rope_theta,
    )
    layer.self_attn.indexer = HyV4IndexerProjections(cfg).bfloat16()
    return layer


@torch.no_grad()
def test_decoder_layer_bare_and_wrapped_attention_are_equal(decoder_layer):
    layer = decoder_layer
    hidden = torch.randn(3, layer.config.hidden_size, dtype=torch.bfloat16)
    mask = hidden.new_full((3, 3), float("-inf")).triu(1)
    positions = torch.arange(3)

    bare = layer(hidden, attention_mask=mask, position_ids=positions)
    layer.self_attn = HyV4AttnWrapper(
        layer.self_attn, layer.layer_idx, None, None, layer.config,
    )
    wrapped = layer(hidden, attention_mask=mask, position_ids=positions)

    assert bare.dtype == wrapped.dtype == torch.bfloat16
    assert torch.equal(bare, wrapped)


@pytest.mark.parametrize(
    ("make_result", "error", "message"),
    [
        pytest.param(lambda x: x.expand(3, -1, -1), TypeError, "must return a tuple",
                     id="tensor-return"),
        pytest.param(lambda x: [x, None, None], TypeError, "must return a tuple",
                     id="list-return"),
        pytest.param(lambda x: (x, None), ValueError, "must return 3 items",
                     id="wrong-arity"),
        pytest.param(lambda x: (None, None, None), TypeError, "must be a tensor",
                     id="non-tensor-output"),
        pytest.param(lambda x: (x[:, :1], None, None), ValueError, "attn_output shape",
                     id="wrong-shape"),
    ],
)
def test_decoder_layer_refuses_invalid_attention_result(
    decoder_layer, make_result, error, message,
):
    class InvalidAttention(nn.Module):
        def forward(self, hidden_states, **kwargs):
            return make_result(hidden_states)

    decoder_layer.self_attn = InvalidAttention()
    hidden = torch.randn(3, decoder_layer.config.hidden_size, dtype=torch.bfloat16)
    with pytest.raises(error, match=f"HyV4 self_attn.*{message}"):
        decoder_layer(hidden)
