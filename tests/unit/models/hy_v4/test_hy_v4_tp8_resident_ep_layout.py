"""Unit tests for HY4 TP=8 attention + world-EP resident MoE layout planning and PSM hooks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from batchgen.models.hy.hy_v4.Parallel_Strategy_Manager import (
    HyV4ParallelStrategyManager,
    _ResidentGateAdapter,
)
from batchgen.models.hy.hy_v4.hy_v4_initializer import HyV4Initializer
from batchgen.models.hy.hy_v4.hy_v4_parameter_server import HyV4ParameterServer
from batchgen.contracts.parallel_declaration import (
    RESIDENCY_RESIDENT,
    SCHEME_EP,
    SCHEME_TP,
    UnsupportedLayoutError,
)


def _make_args(directory, *, world_size=32, prefill_tp=None, decode_tp=None, prefill_mode=None):
    return SimpleNamespace(
        huggingface_ckpt_name="tencent/Hy4",
        cache_dir=str(directory),
        world_size=world_size,
        rank=0,
        global_rank=0,
        local_rank=0,
        kv_dtype="bfloat16",
        prefill_attention_tp=prefill_tp,
        decode_attention_tp=decode_tp,
        prefill_moe_mode=prefill_mode,
        prefill_moe_ep=None,
        decode_moe_ep=None,
        enable_ep_with_offloading=False,
        ep_offloading_ratio=0.0,
        max_prompt_length=4096,
        max_decoding_length=256,
        num_queries=8,
    )


def test_hy4_tp_resident_ep_layout_planning(checkpoint, monkeypatch):
    ckpt_dir, cfg, _ = checkpoint
    # Use a 2-head, 2-expert world_size=2 plan (matches checkpoint's 2 attention heads,
    # while overriding n_routed_experts to 2 via config patch for world=2 divisibility).
    import json

    cfg_path = ckpt_dir / "config.json"
    raw = json.loads(cfg_path.read_text())
    text = raw.get("text_config", raw)
    text["num_attention_heads"] = 4
    text["n_routed_experts"] = 4
    text["num_local_experts"] = 4
    # Patch HyV4ParameterServer to expose matching synthetic tensor shapes without re-writing safetensors.
    from batchgen.models.hy.hy_v4 import hy_v4_initializer as init_mod

    class _FakeServer(HyV4ParameterServer):
        def __init__(self, directory, loaded_cfg, *, load_dfly=False):
            self.load_dfly = load_dfly
            self.skeleton = None
            self.skeleton_state_dict = {}

        def get_weights(self, key):
            return {"dummy.weight": torch.zeros(4, 4, dtype=torch.bfloat16)}

    cfg_path.write_text(json.dumps(raw))
    monkeypatch.setattr(init_mod, "HyV4ParameterServer", _FakeServer)

    args = _make_args(
        ckpt_dir, world_size=4, prefill_tp=2, decode_tp=2, prefill_mode="resident_ep"
    )
    init = HyV4Initializer(args)
    layout = init.get_server_layout()

    assert layout.prefill.attention.scheme == SCHEME_TP
    assert layout.prefill.attention.residency == RESIDENCY_RESIDENT
    assert layout.prefill.attention.group_size == 2
    assert layout.prefill.moe.scheme == SCHEME_EP
    assert layout.prefill.moe.residency == RESIDENCY_RESIDENT
    assert layout.prefill.moe.group_size == 4

    assert layout.decode.attention.scheme == SCHEME_TP
    assert layout.decode.attention.residency == RESIDENCY_RESIDENT
    assert layout.decode.attention.group_size == 2
    assert layout.decode.moe.scheme == SCHEME_EP
    assert layout.decode.moe.residency == RESIDENCY_RESIDENT
    assert layout.decode.moe.group_size == 4

    assert init.engine_config.Module_Batching_Config.prefill_prepack_supported is True

    psm = HyV4ParallelStrategyManager(
        init.loaded_model_config,
        init.engine_config,
        init.model_config,
        core_engine=None,
        skeleton_state_dict=init.skeleton_state_dict,
        local_rank=0,
        global_rank=0,
        world_size=4,
    )
    assert psm.attn_tp_size == 2
    assert psm.default_prefill_moe_mode() == "resident_ep"
    assert psm.prefill_uses_resident_ep() is True
    psm.set_prefill_moe_mode("resident_ep")
    with pytest.raises(UnsupportedLayoutError):
        psm.set_prefill_moe_mode("streamed")


def test_resident_gate_adapter_swaps_order_and_flattens():
    class _FakeGate:
        def __call__(self, x):
            assert x.ndim == 2
            w = torch.full((x.shape[0], 2), 0.5)
            idx = torch.tensor([[1, 3]] * x.shape[0])
            return w, idx

    adapter = _ResidentGateAdapter(_FakeGate())
    idx, w = adapter(torch.zeros(4, 1, 8))
    assert idx.shape == (4, 2) and (idx[:, 0] == 1).all()
    assert w.shape == (4, 2) and (w == 0.5).all()


def test_run_prefill_model_pass_matches_forward_tail_rows():
    from batchgen.models.hy.hy_v4.Parallel_Strategy_Manager import _PhaseModel
    from batchgen.models.hy.hy_v4.config import HyV4Config

    torch.manual_seed(7)
    cfg = HyV4Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        moe_intermediate_size=12,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        kv_lora_rank=8,
        q_lora_rank=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=8,
        index_n_heads=2,
        index_head_dim=8,
        index_topk=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        indexer_types=["full", "shared"],
        layer_types=["deepseek_sparse_attention", "deepseek_sparse_attention"],
        enable_lm_head_fp32=True,
    )
    model = _PhaseModel(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.02)
    input_ids = torch.tensor([[1, 5, 9, 3, 7, 2]], dtype=torch.long)
    full_logits = super(_PhaseModel, model).forward(input_ids)
    tail_rows = torch.tensor([2, 5], dtype=torch.long)
    tail_logits = model.run_prefill_model_pass(input_ids.reshape(-1), tail_rows)
    assert tail_logits.shape == (2, 32)
    assert tail_logits.dtype == torch.float32
    assert torch.allclose(tail_logits, full_logits[tail_rows], atol=1e-5, rtol=1e-5)
    assert model.run_prefill_model_pass(input_ids.reshape(-1), None) is None
