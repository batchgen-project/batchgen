"""HY4-Flash packed prefill, sparse context reads and verify metadata."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from batchgen.contracts.kv_profile import FP8_DS_MLA_BYTES_PER_TOKEN
from batchgen.models.hy.hy_v4_flash.serving_attn import _pack_fp8_ds_mla
from batchgen.models.hy.hy_v4_flash.serving_dfly import HyV4FlashDflySpec
from batchgen.models.spec_verify_contexts import ServingVerifyContexts, capture_prefill_hidden


LAYERS = (25, 29, 33, 37, 41)


def model():
    dsa = "deepseek_sparse_attention"
    cfg = NS(
        model_type="hy_v4_flash", index_topk=2048, kv_lora_rank=512, qk_rope_head_dim=64,
        num_hidden_layers=42, rms_norm_eps=1e-5, index_head_dim=128,
        layer_types=[dsa if i in HyV4FlashDflySpec.dsa_layer_indices else "sliding_attention"
                     for i in range(42)],
        rope_parameters={dsa: {"rope_theta": 1e7}},
        compressed_indexer={"compress_ratio": 4},
        dfly_config=dict(dfly_block_size=6, dfly_num_hidden_layers=5,
                         dfly_target_kv_layers=list(LAYERS), dfly_target_index_layer=list(LAYERS)),
    )
    return NS(config=cfg, model=NS(hc_head=lambda h: h[:, 1]), bind_speculative_rows=Mock())


def contexts(name, dtype, *, k_head_dim=None):
    cfg = NS(kv_dtype=dtype, page_size_tokens=64)
    if k_head_dim is not None:
        cfg.k_head_dim = k_head_dim
    primary = NS(config=cfg, page_table_slot_index_tensor=torch.tensor([1]))
    return ServingVerifyContexts(model=model(), model_name=name, primary=primary,
                                 auxiliary=None, capture=Mock(), max_seqlen=128)


@pytest.mark.parametrize("name", ["hy_v4_flash", "hy4-flash", "hy4-flash-fp8", "tencent/Hy4-flash", "tencent/Hy4-flash-FP8"])
@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, "fp8_ds_mla", torch.uint8])
def test_context_metadata_and_selection_commit(name, kv_dtype):
    with pytest.raises(ValueError, match="kv_dtype"):
        contexts(name, "float16")
    with pytest.raises(ValueError, match="k_head_dim"):
        contexts(name, "fp8_ds_mla", k_head_dim=576)
    packed = kv_dtype in ("fp8_ds_mla", torch.uint8)
    ctx = contexts(name, kv_dtype, k_head_dim=FP8_DS_MLA_BYTES_PER_TOKEN if packed else 576)
    selection = torch.full((1, 2048), -1, dtype=torch.int32)
    selection[0, :4] = torch.tensor([0, 64, 64, 67])
    ctx.bind_rows([NS(selections=dict.fromkeys(LAYERS, selection))], [65], "cpu",
                  retain_selection_history=False)
    view = NS(plan=NS(batch_key=(4,)), state=NS(cache_seqlens=torch.tensor([65])),
              write_widths=torch.tensor([6]), draft_k=5)
    raw_pages = torch.zeros((2, 64, 1, 576), dtype=torch.bfloat16)
    raw_pages[1, 0, 0, :512] = 3.0
    raw_pages[1, 0, 0, 512:] = 7.5
    raw_pages[0, 0, 0, :512] = 5.0
    raw_pages[0, 0, 0, 512:] = -2.25
    if packed:
        pages = _pack_fp8_ds_mla(raw_pages.reshape(-1, 576)).reshape(2, 64, 1, FP8_DS_MLA_BYTES_PER_TOKEN)
    else:
        pages = raw_pages
    table = torch.tensor([[0, 1], [1, 0]])
    ctx.primary.get_layer_kv_with_page_table = lambda layer: (pages, None, table)
    pos = torch.arange(65, 71)[None]
    kv = ctx.target_kv(view, kv_layer=25, index_layer=25, query_positions=pos)
    assert kv.latent.dtype == torch.bfloat16 and kv.rope.dtype == torch.bfloat16
    assert kv.mask.sum(-1).eq(2).all()
    assert kv.latent[0, kv.mask[0, 0], 0].tolist() == [3.0, 5.0]
    assert kv.rope.shape == (1, 2048, 64)
    assert torch.equal(kv.rope[0, kv.mask[0, 0], 0], torch.tensor([7.5, -2.25], dtype=torch.bfloat16))
    assert not kv.latent[0, ~kv.mask[0, 0]].any()
    assert not kv.rope[0, ~kv.mask[0, 0]].any()
    with pytest.raises(ValueError, match="undeclared"):
        ctx.target_kv(view, kv_layer=25, index_layer=29, query_positions=pos)
    metadata = ctx.metadata(view, pos)
    assert metadata["verify_context"] is ctx
    assert metadata["sequence_ids"] == (4,)
    ctx.metadata(view, pos)
    ctx.model.bind_speculative_rows.assert_called_once_with((4,), (65,))
    ctx.last_topk.update({i: pos[:, :, None].expand(-1, -1, 2048).int() for i in LAYERS})
    result = ctx.accepted_selections(view, torch.tensor([3]), latest_only=True)
    assert all(result[i].eq(67).all() for i in LAYERS)
    with pytest.raises(ValueError, match="verify shape"):
        ctx.metadata(view, pos[:, :5])


@pytest.mark.parametrize("collapse", [True, False])
def test_packed_capture_lifetime(collapse):
    target = model()
    h = torch.arange(24).view(3, 4, 2)
    with capture_prefill_hidden(target, (41,), collapse_ihc=collapse) as taps:
        options = target._flash_prefill_capture
        assert options["capture_layer_indices"] == (41,)
        options["hidden_callback"](41, h)
        for i in LAYERS:
            options["selection_callback"](i, torch.full((3, 2048), i, dtype=torch.int32))
    assert torch.equal(taps[41], h[:, 1] if collapse else h)
    assert all(taps.selections[i][0].eq(i).all() for i in LAYERS)
    assert not hasattr(target, "_flash_prefill_capture")
    with pytest.raises(RuntimeError, match="omitted"):
        with capture_prefill_hidden(target, (41,)):
            pass
    assert not hasattr(target, "_flash_prefill_capture")
