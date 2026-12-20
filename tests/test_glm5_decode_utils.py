import os
import sys
import types

import torch
import pytest

from tests.triton_cpu_stub import install_triton_cpu_stub

install_triton_cpu_stub()

from batchgen.config.decode_strategy import normalize_attn_mode
from batchgen.ops.attention.dsa.sparse_gather import sparse_gather_from_paged_kv
from batchgen.cuda_graph import BatchSizeBucketing
from batchgen.models.glm.glm5.decode_utils import (
    build_flat_paged_gather_indices,
    build_batch_slot_indices,
    build_paged_gather_cache_key,
    build_clamped_dense_token_indices,
    clamp_token_indices_to_seqlens,
    reorder_block_table_to_batch_slots,
)
from batchgen.models.glm.glm5.cuda_graph_policy import (
    GLM5_POWER_OF_TWO_BUCKETS_32,
    glm5_any_cuda_graph_requested_for_model,
    glm5_cuda_graph_bucket_for_batch_size,
    glm5_dsa_cuda_graph_requested_for_model,
    glm5_moe_graph_bucket_capacity,
    glm5_moe_cuda_graph_requested_for_model,
    glm5_segmented_cuda_graph_requested_for_model,
    glm5_whole_model_cuda_graph_requested_for_model,
)
from batchgen.models.glm.glm5.model import (
    Glm5MoE,
    _glm5_moe_3d_blockwise_supported,
    _glm5_moe_router_mode,
)
import batchgen.models.glm.glm5.model as glm5_model
from batchgen.models.glm.glm5.wrappers import GLM5AttnWrapper
from batchgen.models.wrappers import AttnWrapperBase
from tests.worker.worker_fakes import make_graph_state


def test_glm53_whole_model_graph_requires_explicit_enable():
    assert not glm5_whole_model_cuda_graph_requested_for_model(
        "zai-org/GLM-5.3-FP8", enable_cuda_graph=False
    )
    assert glm5_whole_model_cuda_graph_requested_for_model(
        "zai-org/GLM-5.3-FP8", enable_cuda_graph=True
    )


def test_build_clamped_dense_token_indices_caps_each_row():
    cache_seqlens = torch.tensor([1, 65, 128], dtype=torch.int32)

    indices = build_clamped_dense_token_indices(
        cache_seqlens,
        max_seqlen=128,
        device=torch.device("cpu"),
    )

    assert indices.shape == (3, 128)
    assert indices[0, :6].tolist() == [0, 0, 0, 0, 0, 0]
    assert indices[1, 60:68].tolist() == [60, 61, 62, 63, 64, 64, 64, 64]
    assert indices[2, 124:128].tolist() == [124, 125, 126, 127]
    assert bool(
        (indices <= (cache_seqlens.to(torch.long) - 1).unsqueeze(-1)).all().item()
    )


def test_glm5_moe_router_mode_defaults_to_cublas(monkeypatch):
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "batchgen_debug", {})
    monkeypatch.delenv("BATCHGEN_GLM5_MOE_ROUTER_MODE", raising=False)

    assert _glm5_moe_router_mode() == "cublas"


def test_glm5_moe_router_mode_batch_debug_overrides_env(monkeypatch):
    monkeypatch.setattr(
        AttnWrapperBase.current_phase_state(),
        "batchgen_debug",
        {"glm5_moe_router_mode": "cublas"},
    )
    monkeypatch.setenv("BATCHGEN_GLM5_MOE_ROUTER_MODE", "custom")

    assert _glm5_moe_router_mode() == "cublas"


def test_glm5_moe_router_mode_rejects_unknown_values(monkeypatch):
    monkeypatch.setattr(
        AttnWrapperBase.current_phase_state(),
        "batchgen_debug",
        {"glm5_moe_router_mode": "not-a-router"},
    )
    monkeypatch.setenv("BATCHGEN_GLM5_MOE_ROUTER_MODE", "custom")

    assert _glm5_moe_router_mode() == "cublas"


def test_glm5_moe_3d_blockwise_requires_all_persistent_experts():
    assert _glm5_moe_3d_blockwise_supported(
        experts_per_rank=16,
        num_persistent_local_experts=16,
        enable_ep_offloading=False,
    )
    assert not _glm5_moe_3d_blockwise_supported(
        experts_per_rank=32,
        num_persistent_local_experts=24,
        enable_ep_offloading=False,
    )
    assert not _glm5_moe_3d_blockwise_supported(
        experts_per_rank=32,
        num_persistent_local_experts=32,
        enable_ep_offloading=True,
    )


def test_clamp_token_indices_to_seqlens_caps_topk_tail():
    indices = torch.tensor([[0, 1, 2, 9], [5, 8, 9, 10]], dtype=torch.long)
    cache_seqlens = torch.tensor([3, 9], dtype=torch.int32)

    clamped = clamp_token_indices_to_seqlens(indices, cache_seqlens)

    assert clamped.tolist() == [[0, 1, 2, 2], [5, 8, 8, 8]]


def test_clamped_dense_indices_prevent_stale_tail_reads(monkeypatch):
    monkeypatch.setattr("batchgen.ops.attention.dsa.sparse_gather._fused_paged_gather", None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    page_size = 64
    blocked_k = torch.zeros(4, page_size, 1, 1, dtype=torch.float32, device=device)

    blocked_k[0, :, 0, 0] = 1000 + torch.arange(page_size, device=device)
    blocked_k[1, 0, 0, 0] = 2000
    blocked_k[1, 1:, 0, 0] = 9000 + torch.arange(page_size - 1, device=device)
    blocked_k[2, :, 0, 0] = 3000 + torch.arange(page_size, device=device)
    blocked_k[3, :, 0, 0] = 4000 + torch.arange(page_size, device=device)

    block_table = torch.tensor([[0, 1, -1], [2, 3, -1]], dtype=torch.int64, device=device)
    cache_seqlens = torch.tensor([65, 128], dtype=torch.int32, device=device)

    clamped_indices = build_clamped_dense_token_indices(
        cache_seqlens,
        max_seqlen=128,
        device=device,
    )
    gathered = sparse_gather_from_paged_kv(
        blocked_k, block_table, clamped_indices, page_size
    ).squeeze(-1).squeeze(-1)

    assert gathered[0, 60:68].tolist() == [1060.0, 1061.0, 1062.0, 1063.0, 2000.0, 2000.0, 2000.0, 2000.0]
    assert not bool((gathered[0, 65:128] >= 9000).any().item())


def test_build_batch_slot_indices_uses_explicit_slot_mapping():
    slots = build_batch_slot_indices(
        current_batch=[105, 101, 109],
        seq_id_to_slot={101: 0, 105: 2, 109: 1},
        batch_size=3,
        device=torch.device("cpu"),
    )

    assert slots.tolist() == [2, 0, 1]


def test_reordered_block_table_prevents_cross_sequence_reads(monkeypatch):
    monkeypatch.setattr("batchgen.ops.attention.dsa.sparse_gather._fused_paged_gather", None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    page_size = 4
    blocked_k = torch.zeros(2, page_size, 1, 1, dtype=torch.float32, device=device)
    blocked_k[0, :, 0, 0] = torch.tensor([100.0, 101.0, 102.0, 103.0], device=device)
    blocked_k[1, :, 0, 0] = torch.tensor([200.0, 201.0, 202.0, 203.0], device=device)

    slot_order_block_table = torch.tensor([[1, -1], [0, -1]], dtype=torch.int64, device=device)
    top_k_indices = torch.tensor([[0, 1], [0, 1]], dtype=torch.long, device=device)

    wrong = sparse_gather_from_paged_kv(
        blocked_k, slot_order_block_table, top_k_indices, page_size
    ).squeeze(-1).squeeze(-1)

    reordered = reorder_block_table_to_batch_slots(
        slot_order_block_table,
        torch.tensor([1, 0], dtype=torch.int32, device=device),
    )
    fixed = sparse_gather_from_paged_kv(
        blocked_k, reordered, top_k_indices, page_size
    ).squeeze(-1).squeeze(-1)

    assert wrong.tolist() == [[200.0, 201.0], [100.0, 101.0]]
    assert fixed.tolist() == [[100.0, 101.0], [200.0, 201.0]]


def test_glm5_dsa_selector_preserves_dense_short_circuit():
    pytest.importorskip("flash_attn_interface")
    from batchgen.models.glm.glm5.glm5_decode_selector import _select_glm5_dsa_indices

    class FakeIndexer:
        index_topk = 8

        def __init__(self):
            self.calls = []

        def score_and_select_paged(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            raise AssertionError("short rows must not run indexer scoring")

    class FakeManager:
        config = type("Config", (), {"page_size_tokens": 4})()

        def get_layer_kv_with_page_table(self, layer_idx):
            raise AssertionError("short rows must not fetch aux page tables")

    indexer = FakeIndexer()
    wrapper = type(
        "Wrapper",
        (),
        {"module": type("Module", (), {"indexer": indexer})(), "layer_idx": 0},
    )()
    old_short_count = GLM5AttnWrapper._dsa_short_count
    GLM5AttnWrapper._dsa_short_count = None
    try:
        top_k, branch, row_modes = _select_glm5_dsa_indices(
            wrapper,
            hidden_states=torch.zeros(3, 1, 4),
            q_a_normed=torch.zeros(3, 4),
            cache_seqlens=torch.tensor([2, 4, 6], dtype=torch.int32),
            max_seqlen=128,
            new_token_pos=torch.tensor([1, 3, 5], dtype=torch.int64),
            gpu_paged_kv_manager_aux=FakeManager(),
            aux_slot_indices=torch.tensor([0, 1, 2], dtype=torch.int32),
        )
    finally:
        GLM5AttnWrapper._dsa_short_count = old_short_count

    assert branch == "dense-short-circuit"
    assert row_modes.tolist() == [0, 0, 0]
    assert top_k.tolist() == [
        [0, 1, 1, 1, 1, 1, 1, 1],
        [0, 1, 2, 3, 3, 3, 3, 3],
        [0, 1, 2, 3, 4, 5, 5, 5],
    ]
    assert indexer.calls == []


def test_glm5_dsa_selector_scores_only_long_rows_in_mixed_batch():
    pytest.importorskip("flash_attn_interface")
    from batchgen.models.glm.glm5.glm5_decode_selector import _select_glm5_dsa_indices

    class FakeIndexer:
        index_topk = 8

        def __init__(self):
            self.seen = None

        def score_and_select_paged(
            self,
            q_a,
            hidden_states,
            indexer_blocked_k,
            idx_block_table,
            cache_seqlens,
            manager,
            page_size,
            *,
            positions,
            max_seqlen,
        ):
            self.seen = {
                "q_a_shape": tuple(q_a.shape),
                "hidden_shape": tuple(hidden_states.shape),
                "block_table": idx_block_table.clone(),
                "cache_seqlens": cache_seqlens.clone(),
                "positions": positions.clone(),
                "page_size": page_size,
                "max_seqlen": max_seqlen,
            }
            return torch.tensor(
                [
                    [10, 11, 12, 13, 14, 15, 16, 17],
                    [20, 21, 22, 23, 24, 25, 26, 27],
                ],
                dtype=torch.long,
            )

    class FakeManager:
        config = type("Config", (), {"page_size_tokens": 4})()

        def get_layer_kv_with_page_table(self, layer_idx):
            blocked_k = torch.empty(1)
            block_table = torch.tensor(
                [
                    [100, 101, 102],
                    [200, 201, 202],
                    [300, 301, 302],
                    [400, 401, 402],
                ],
                dtype=torch.int32,
            )
            return blocked_k, None, block_table

    indexer = FakeIndexer()
    wrapper = type(
        "Wrapper",
        (),
        {"module": type("Module", (), {"indexer": indexer})(), "layer_idx": 0},
    )()
    old_short_count = GLM5AttnWrapper._dsa_short_count
    GLM5AttnWrapper._dsa_short_count = 2
    try:
        top_k, branch, row_modes = _select_glm5_dsa_indices(
            wrapper,
            hidden_states=torch.zeros(4, 1, 4),
            q_a_normed=torch.zeros(4, 4),
            cache_seqlens=torch.tensor([3, 10, 5, 12], dtype=torch.int32),
            max_seqlen=128,
            new_token_pos=torch.tensor([2, 9, 4, 11], dtype=torch.int64),
            gpu_paged_kv_manager_aux=FakeManager(),
            aux_slot_indices=torch.tensor([3, 1, 2, 0], dtype=torch.int32),
        )
    finally:
        GLM5AttnWrapper._dsa_short_count = old_short_count

    assert branch == "mixed"
    assert row_modes.tolist() == [0, 1, 0, 1]
    assert top_k.tolist() == [
        [0, 1, 2, 2, 2, 2, 2, 2],
        [10, 11, 12, 13, 14, 15, 16, 17],
        [0, 1, 2, 3, 4, 4, 4, 4],
        [20, 21, 22, 23, 24, 25, 26, 27],
    ]
    assert indexer.seen["q_a_shape"] == (2, 1, 4)
    assert indexer.seen["hidden_shape"] == (2, 1, 4)
    assert indexer.seen["cache_seqlens"].tolist() == [10, 12]
    assert indexer.seen["positions"].tolist() == [9, 11]
    assert indexer.seen["max_seqlen"] == 12
    assert indexer.seen["block_table"].tolist() == [
        [200, 201, 202],
        [100, 101, 102],
    ]


def test_paged_gather_cache_key_invalidates_in_place_page_table_rebuild():
    block_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int64)
    original_ptr = block_table.data_ptr()

    key_v1 = build_paged_gather_cache_key(
        block_table,
        max_seqlen=4,
        page_size=2,
        page_table_version=1,
    )
    flat_v1 = build_flat_paged_gather_indices(
        block_table,
        max_seqlen=4,
        page_size=2,
    )

    block_table[:, :] = torch.tensor([[2, 3], [0, 1]], dtype=torch.int64)
    rebuilt_ptr = block_table.data_ptr()
    flat_v2 = build_flat_paged_gather_indices(
        block_table,
        max_seqlen=4,
        page_size=2,
    )
    key_v2 = build_paged_gather_cache_key(
        block_table,
        max_seqlen=4,
        page_size=2,
        page_table_version=2,
    )

    assert rebuilt_ptr == original_ptr
    assert key_v1 != key_v2
    assert flat_v1.tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert flat_v2.tolist() == [4, 5, 6, 7, 0, 1, 2, 3]


def test_glm5_compare_tensor_summary_exact_checks_bfloat_values():
    graph = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    eager = torch.tensor([1.0078125, 2.0], dtype=torch.bfloat16)

    failed, summary = GLM5AttnWrapper._compare_tensor_summary(
        "primary_k_tensor",
        graph,
        eager,
        exact=True,
    )

    assert failed
    assert "mismatch=1/2" in summary


def test_glm5_dsa_graph_segment_inputs_expose_rotated_q_rope(monkeypatch):
    flash_attn_mod = types.ModuleType("flash_attn_interface")
    flash_attn_mod.flash_attn_varlen_func = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "flash_attn_interface", flash_attn_mod)
    fa3_mod = types.ModuleType("batchgen.ops.attention.mla.fa3_backend")
    fa3_mod.act_quant = lambda x: (x, torch.ones(x.shape[0], 1, dtype=torch.float32, device=x.device))
    flashmla_backend_mod = types.ModuleType("batchgen.ops.attention.mla.flashmla_backend")
    flashmla_backend_mod.deepseek_v3_dequantization = lambda weight, scale: weight
    rope_mod = types.ModuleType("batchgen_kernels.triton.fused_rmsnorm_rope")
    rope_mod.fused_rmsnorm_rope_with_q_native = lambda *args, **kwargs: None
    gemm_mod = types.ModuleType("batchgen.ops.gemm.w8a8_deepgemm")
    gemm_mod.w8a8_deepgemm = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "batchgen.ops.attention.mla.fa3_backend", fa3_mod)
    monkeypatch.setitem(sys.modules, "batchgen.ops.attention.mla.flashmla_backend", flashmla_backend_mod)
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.fused_rmsnorm_rope", rope_mod)
    monkeypatch.setitem(sys.modules, "batchgen.ops.gemm.w8a8_deepgemm", gemm_mod)

    from batchgen.models.glm.glm5 import glm5_decode_selector as selector

    batch_size = 2
    num_heads = 2
    qk_nope = 3
    qk_rope = 2
    q_head_dim = qk_nope + qk_rope
    kv_lora_rank = 4
    q_rank = 4
    index_heads = 2
    index_dim = 4

    def fake_act_quant(x):
        return x, torch.ones(x.shape[0], 1, dtype=torch.float32, device=x.device)

    def fake_w8a8(x, x_scale, weight, weight_scale):
        if weight == "q_a":
            return torch.arange(
                x.shape[0] * q_rank, dtype=torch.float32, device=x.device,
            ).view(x.shape[0], q_rank).to(torch.bfloat16)
        if weight == "q_b":
            return torch.arange(
                x.shape[0] * num_heads * q_head_dim,
                dtype=torch.float32,
                device=x.device,
            ).view(x.shape[0], num_heads * q_head_dim).to(torch.bfloat16)
        if weight == "kv_a":
            return torch.zeros(
                x.shape[0],
                kv_lora_rank + qk_rope,
                dtype=torch.bfloat16,
                device=x.device,
            )
        raise AssertionError(weight)

    def fake_fused_rmsnorm_rope(
        new_compressed_kv,
        q_pe,
        cos,
        sin,
        position_ids,
        weight,
        kv_lora,
        rope_dim,
        *,
        eps,
    ):
        q_pe.add_(100)
        return torch.zeros_like(new_compressed_kv)

    monkeypatch.setattr(selector, "act_quant", fake_act_quant)
    monkeypatch.setattr(selector, "w8a8_deepgemm", fake_w8a8)
    monkeypatch.setattr(selector, "_fused_rmsnorm_rope", fake_fused_rmsnorm_rope)

    kv_proj_mod = types.ModuleType("batchgen_kernels.attention.dsa.indexer_projection")
    kv_proj_mod.project = lambda hidden_flat, weights, module: torch.zeros(
        hidden_flat.shape[0],
        index_dim,
        dtype=torch.bfloat16,
        device=hidden_flat.device,
    )
    score_mod = types.ModuleType("batchgen_kernels.attention.dsa.fused_indexer_score")
    score_mod.compute_head_gates = lambda hidden_flat, weight, heads, dim: torch.ones(
        hidden_flat.shape[0],
        heads,
        dtype=torch.float32,
        device=hidden_flat.device,
    )
    monkeypatch.setitem(
        sys.modules,
        "batchgen_kernels.attention.dsa.indexer_projection",
        kv_proj_mod,
    )
    monkeypatch.setitem(
        sys.modules,
        "batchgen_kernels.attention.dsa.fused_indexer_score",
        score_mod,
    )

    class FakeLayerNorm:
        weight = torch.ones(kv_lora_rank)
        eps = 1e-6

        def __call__(self, x):
            return x

    class FakeIndexer:
        index_n_heads = index_heads
        index_head_dim = index_dim
        weights_proj = type("WeightsProj", (), {"weight": torch.ones(index_heads, index_dim)})()

        def k_norm(self, x):
            return x

        def _fused_rope_hadamard_or_fallback(
            self, x, positions, *, max_seqlen, apply_hadamard=True
        ):
            return x

    class FakeAttn:
        def __init__(self):
            self.qk_nope_head_dim = qk_nope
            self.qk_rope_head_dim = qk_rope
            self.q_head_dim = q_head_dim
            self.num_heads = num_heads
            self.kv_lora_rank = kv_lora_rank
            self.q_a_proj = type("Proj", (), {"weight": "q_a"})()
            self.q_b_proj = type("Proj", (), {"weight": "q_b"})()
            self.kv_a_proj_with_mqa = type("Proj", (), {"weight": "kv_a"})()
            self.q_a_layernorm = FakeLayerNorm()
            self.kv_a_layernorm = FakeLayerNorm()
            self.indexer = FakeIndexer()

        def rotary_emb(self, q_pe, *, seq_len):
            return torch.ones(1), torch.zeros(1)

    class FakePageTableManager:
        seq_id_to_slot = {101: 1, 102: 0}

    class FakeManager:
        device = torch.device("cpu")
        _gpu_page_table_manager = FakePageTableManager()
        # ``aux_manager_applies_hadamard`` resolves the indexer rotation from
        # the two config facts that allocated the aux cache -- it builds a
        # zero-element meta probe of this element type and carrier and asks the
        # page-split discriminator. This segment's synthetic indexer head dim
        # is 4, so a 1-byte page-split carrier is 4 K bytes + 4 scale bytes =
        # 8, and the route resolves to rotation OFF.
        config = type(
            "Config",
            (),
            {
                "page_size_tokens": 4,
                "k_head_dim": 8,
                "kv_dtype": torch.float8_e4m3fn,
            },
        )()

        def update_layer_decode_new_token(self, *args, **kwargs):
            raise AssertionError("write_kv=False should not update caches")

    wrapper = type(
        "Wrapper",
        (),
        {
            "weight_dequant_scale": {
                "q_a_proj.weight_scale_inv": None,
                "q_b_proj.weight_scale_inv": None,
                "kv_a_proj_with_mqa.weight_scale_inv": None,
            },
            "module": FakeAttn(),
            "layer_idx": 0,
            "_indexer_cuda_weights": object(),
            "_indexer_cuda_module": object(),
        },
    )()
    hidden_states = torch.zeros(batch_size, 1, q_rank, dtype=torch.bfloat16)
    position_ids = torch.tensor([[7], [8]], dtype=torch.int64)
    cache_seqlens = torch.tensor([8, 9], dtype=torch.int32)

    ps = AttnWrapperBase.current_phase_state()
    old_batch = ps.cur_batch
    ps.cur_batch = [101, 102]
    try:
        graph_inputs = selector.build_glm5_dsa_graph_segment_inputs(
            wrapper,
            hidden_states,
            position_ids,
            cache_seqlens,
            max_seqlen=16,
            gpu_paged_kv_manager=FakeManager(),
            gpu_paged_kv_manager_aux=FakeManager(),
            write_kv=False,
        )
    finally:
        ps.cur_batch = old_batch

    raw_q = fake_w8a8(
        torch.empty(batch_size, q_rank),
        None,
        "q_b",
        None,
    ).view(batch_size, 1, num_heads, q_head_dim).transpose(1, 2)
    expected_q_rope = raw_q[..., qk_nope:].squeeze(2).contiguous() + 100

    torch.testing.assert_close(graph_inputs.q_rope, expected_q_rope)
    torch.testing.assert_close(
        graph_inputs.q_nope,
        raw_q[..., :qk_nope].squeeze(2).contiguous(),
    )
    assert graph_inputs.primary_slot_indices.tolist() == [1, 0]
    assert graph_inputs.aux_slot_indices.tolist() == [1, 0]


def test_glm5_whole_model_graph_policy_is_cli_only_and_glm5_fp8_only():
    env = {"BATCHGEN_GLM5_WHOLE_MODEL_CUDA_GRAPH": "1"}

    # Phase C retired the env request path: --enable-cuda-graph is the only switch.
    assert not glm5_whole_model_cuda_graph_requested_for_model(
        "zai-org/GLM-5-FP8", environ=env
    )
    assert glm5_whole_model_cuda_graph_requested_for_model(
        "zai-org/GLM-5-FP8",
        enable_cuda_graph=True,
        environ={},
    )
    assert not glm5_whole_model_cuda_graph_requested_for_model(
        "gpt-oss-120b", environ=env
    )
    assert not glm5_whole_model_cuda_graph_requested_for_model(
        "zai-org/GLM-5-FP8", environ={}
    )
    assert not glm5_whole_model_cuda_graph_requested_for_model(
        "zai-org/GLM-5",
        enable_cuda_graph=True,
        environ={},
    )


def test_glm5_graph_routing_is_decided_by_the_cli_flag_alone():
    """S6c: the server-level graph mode comes only from the CLI. The
    whole-model compare is a per-batch choice inside that mode
    (``debug_state.glm5_whole_model_graph_compare``) and no longer feeds
    the routing predicates; the retired compare env var is not read."""
    model_name = "zai-org/GLM-5-FP8"

    assert not glm5_any_cuda_graph_requested_for_model(model_name)
    assert glm5_any_cuda_graph_requested_for_model(model_name, enable_cuda_graph=True)
    assert not glm5_any_cuda_graph_requested_for_model("gpt-oss-120b", enable_cuda_graph=True)
    import inspect

    assert list(inspect.signature(glm5_any_cuda_graph_requested_for_model).parameters) == [
        "model_name", "enable_cuda_graph",
    ]


def test_glm5_normalized_decode_attn_mode_uses_continuous_path():
    # The GLM family declares its single decode path at its planner (the
    # registration seam); the shared owner applies it after validating raw.
    from batchgen.models.glm.glm5.planner import GLM5Planner
    from batchgen.planner.base_planner import BasePlanner

    assert GLM5Planner.FORCED_DECODE_MODE == 3
    assert BasePlanner.FORCED_DECODE_MODE is None
    assert normalize_attn_mode(1, GLM5Planner.FORCED_DECODE_MODE) == 3
    assert normalize_attn_mode(0, GLM5Planner.FORCED_DECODE_MODE) == 3
    assert normalize_attn_mode(1, BasePlanner.FORCED_DECODE_MODE) == 1


def test_glm5_enable_cuda_graph_defaults_to_whole_model_graph():
    env = {}

    assert glm5_whole_model_cuda_graph_requested_for_model(
        "zai-org/GLM-5-FP8",
        enable_cuda_graph=True,
        environ=env,
    )
    assert glm5_whole_model_cuda_graph_requested_for_model(
        "zai-org/GLM-5.1-FP8",
        enable_cuda_graph=True,
        environ=env,
    )
    assert glm5_whole_model_cuda_graph_requested_for_model(
        "zai-org/GLM-5.2-FP8",
        enable_cuda_graph=True,
        environ=env,
    )
    assert not glm5_dsa_cuda_graph_requested_for_model(
        "zai-org/GLM-5-FP8",
        enable_cuda_graph=True,
        environ=env,
    )
    assert not glm5_moe_cuda_graph_requested_for_model(
        "zai-org/GLM-5.1-FP8",
        enable_cuda_graph=True,
        environ=env,
    )
    assert not glm5_segmented_cuda_graph_requested_for_model(
        "zai-org/GLM-5-FP8",
        enable_cuda_graph=True,
        environ=env,
    )
    assert glm5_any_cuda_graph_requested_for_model(
        "zai-org/GLM-5.1-FP8",
        enable_cuda_graph=True,
    )
    assert glm5_any_cuda_graph_requested_for_model(
        "zai-org/GLM-5.2-FP8",
        enable_cuda_graph=True,
    )
    assert not glm5_whole_model_cuda_graph_requested_for_model(
        "zai-org/GLM-5-FP8",
        enable_cuda_graph=False,
        environ=env,
    )
    assert not glm5_whole_model_cuda_graph_requested_for_model(
        "zai-org/GLM-5",
        enable_cuda_graph=True,
        environ=env,
    )
    assert not glm5_any_cuda_graph_requested_for_model(
        "gpt-oss-120b",
        enable_cuda_graph=True,
    )


def test_server_enable_cuda_graph_flag_is_user_facing(tmp_path, monkeypatch):
    import batchgen.server.server_args as server_args_module

    monkeypatch.delenv("BATCHGEN_SEGMENTED_GRAPH", raising=False)
    monkeypatch.delenv("BATCHGEN_GLM5_DSA_CUDA_GRAPH", raising=False)
    monkeypatch.delenv("BATCHGEN_GLM5_MOE_CUDA_GRAPH", raising=False)
    monkeypatch.delenv("BATCHGEN_GLM5_WHOLE_MODEL_CUDA_GRAPH", raising=False)
    monkeypatch.setattr(server_args_module, "is_port_available", lambda port: True)

    args = server_args_module.prepare_server_args([
        "--model",
        "zai-org/GLM-5-FP8",
        "--listen-port",
        "11999",
        "--enable-cuda-graph",
        "--storage-path",
        str(tmp_path / "storage"),
        "--host-kv-cache-size",
        "64",
    ])

    assert args.enable_cuda_graph
    assert not args.disable_cuda_graphs
    assert "BATCHGEN_SEGMENTED_GRAPH" not in os.environ
    assert "BATCHGEN_GLM5_DSA_CUDA_GRAPH" not in os.environ
    assert "BATCHGEN_GLM5_MOE_CUDA_GRAPH" not in os.environ
    assert "BATCHGEN_GLM5_WHOLE_MODEL_CUDA_GRAPH" not in os.environ


def test_server_disable_cuda_graphs_sets_no_glm_env(tmp_path, monkeypatch):
    """S6c: no compare env var exists any more, so --disable-cuda-graphs no
    longer pins one; the flag alone disables the graph mode."""
    import batchgen.server.server_args as server_args_module

    monkeypatch.setattr(server_args_module, "is_port_available", lambda port: True)
    env_before = dict(os.environ)

    args = server_args_module.prepare_server_args([
        "--model",
        "zai-org/GLM-5-FP8",
        "--listen-port",
        "12000",
        "--disable-cuda-graphs",
        "--storage-path",
        str(tmp_path / "storage"),
        "--host-kv-cache-size",
        "64",
    ])

    assert not args.enable_cuda_graph
    assert args.disable_cuda_graphs
    assert not hasattr(server_args_module, "_apply_cuda_graph_cli_env_defaults")
    assert {k: v for k, v in os.environ.items() if k.startswith("BATCHGEN_GLM5_")} == {
        k: v for k, v in env_before.items() if k.startswith("BATCHGEN_GLM5_")
    }


def test_worker_enable_cuda_graph_requests_glm5_whole_model_path(monkeypatch):
    from batchgen.worker.engine.batchgen_worker import BatchGenWorker
    from batchgen.cuda_graph.adapter import BatchState, GraphMode
    from batchgen.models.glm.glm5.cuda_graph_adapter import Glm5CudaGraphAdapter

    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "batchgen_debug", {}, raising=False)

    adapter = Glm5CudaGraphAdapter(
        model_config=types.SimpleNamespace(),
        engine_config=types.SimpleNamespace(),
        world_size=1,
        rank=0,
    )
    worker = object.__new__(BatchGenWorker)
    worker.model_name = "zai-org/GLM-5-FP8"
    worker.args = types.SimpleNamespace(enable_cuda_graph=True, disable_cuda_graphs=False)
    worker.engine_config = types.SimpleNamespace(
        Basic_Config=types.SimpleNamespace(enable_cuda_graphs=True)
    )
    worker._debug_state_values = None
    worker._graph = make_graph_state()
    worker._graph.cuda_graph_adapter = adapter
    worker._graph.cuda_graph_manager = None

    assert worker._whole_model_decode_graphs_requested()
    decision = adapter.eligibility(
        BatchState(
            local_bsz=1,
            max_rank_bsz=1,
            rank_token_counts=None,
            cache_seqlens=None,
            position_ids=None,
            max_seqlen=0,
            cur_batch_sequence_ids=(),
            gpu_kv_manager=None,
            decode_iter=0,
            graph_required=True,
        )
    )
    assert decision.mode is GraphMode.EAGER
    assert decision.bucket is None
    assert decision.reason == "adapter_not_built"

    worker.args = types.SimpleNamespace(enable_cuda_graph=True, disable_cuda_graphs=True)
    assert not worker._whole_model_decode_graphs_requested()


def test_glm5_dispatch_trace_records_requested_paths(monkeypatch):
    from batchgen.worker.engine.batchgen_worker import BatchGenWorker

    ps = AttnWrapperBase.current_phase_state()
    monkeypatch.setattr(
        ps,
        "batchgen_debug",
        {
            "glm5_dispatch_trace": True,
        },
        raising=False,
    )
    monkeypatch.setattr(GLM5AttnWrapper, "glm5_dispatch_trace_enabled", False, raising=False)
    monkeypatch.setattr(GLM5AttnWrapper, "glm5_dispatch_trace_id", None, raising=False)
    monkeypatch.setattr(GLM5AttnWrapper, "glm5_dispatch_trace_context", None, raising=False)
    monkeypatch.setattr(GLM5AttnWrapper, "glm5_dispatch_counts", {}, raising=False)
    monkeypatch.setattr(GLM5AttnWrapper, "glm5_dispatch_seen", set(), raising=False)

    from batchgen.models.glm.glm5.Parallel_Strategy_Manager import (
        GLM5ParallelStrategyManager,
    )

    worker = object.__new__(BatchGenWorker)
    worker.rank = 0
    from batchgen.worker.decode_engine import configure_decode_dispatch_trace_for_round

    worker.parallel_manager = object.__new__(GLM5ParallelStrategyManager)
    deps = types.SimpleNamespace(attn_wrapper_base=AttnWrapperBase, rank_ctx=worker,
                                 parallel_manager=worker.parallel_manager)
    seqs = [
        types.SimpleNamespace(batch_id="batch-a", global_idx=7),
        types.SimpleNamespace(batch_id="batch-a", global_idx=3),
    ]

    configure_decode_dispatch_trace_for_round(deps, seqs)
    assert GLM5AttnWrapper.glm5_dispatch_trace_enabled
    assert GLM5AttnWrapper.glm5_dispatch_trace_context == {
        "rank": 0,
        "batch_ids": "batch-a",
        "global_ids": "3,7",
        "bsz": 2,
        "glm5_moe_router_mode": "-",
    }

    AttnWrapperBase.record_glm5_dispatch(
        kind="dsa",
        path="eager",
        layer_idx=0,
        bsz=2,
        reason="debug mode requested eager",
    )
    AttnWrapperBase.record_glm5_dispatch(
        kind="dsa",
        path="eager",
        layer_idx=1,
        bsz=2,
        reason="debug mode requested eager",
    )
    AttnWrapperBase.record_glm5_dispatch(
        kind="moe",
        path="graph",
        layer_idx=3,
        bsz=2,
        reason="graph replay",
    )

    assert GLM5AttnWrapper.glm5_dispatch_counts == {
        "dsa_eager": 2,
        "moe_graph": 1,
    }

    monkeypatch.setattr(ps, "batchgen_debug", {}, raising=False)
    configure_decode_dispatch_trace_for_round(deps, seqs)
    assert not GLM5AttnWrapper.glm5_dispatch_trace_enabled
    assert GLM5AttnWrapper.glm5_dispatch_counts == {}


def test_glm5_power2_graph_buckets_cover_local_batches_to_32():
    buckets = GLM5_POWER_OF_TWO_BUCKETS_32

    assert buckets == [1, 2, 4, 8, 16, 32]
    assert [
        glm5_cuda_graph_bucket_for_batch_size(batch_size, buckets)
        for batch_size in [0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33]
    ] == [None, 1, 2, 4, 4, 8, 8, 16, 16, 32, 32, None]


def test_glm5_moe_power2_bucket_32_represents_global_512_rows():
    buckets = GLM5_POWER_OF_TWO_BUCKETS_32

    assert glm5_moe_graph_bucket_capacity(
        max_rank_batch_size=16,
        world_size=16,
        bucket_sizes=buckets,
    ) == (16, 256)
    assert glm5_moe_graph_bucket_capacity(
        max_rank_batch_size=17,
        world_size=16,
        bucket_sizes=buckets,
    ) == (32, 512)
    assert glm5_moe_graph_bucket_capacity(
        max_rank_batch_size=32,
        world_size=16,
        bucket_sizes=buckets,
    ) == (32, 512)
    assert glm5_moe_graph_bucket_capacity(
        max_rank_batch_size=33,
        world_size=16,
        bucket_sizes=buckets,
    ) is None


def test_glm5_moe_graph_capacity_validates_world_size():
    with pytest.raises(ValueError, match="world_size must be positive"):
        glm5_moe_graph_bucket_capacity(
            max_rank_batch_size=1,
            world_size=0,
        )


def test_glm5_gpu_kv_config_uses_deployment_context_for_graph_page_table():
    from batchgen.worker.engine.batchgen_worker import BatchGenWorker
    from batchgen.worker.kv_capacity_engine import KVCapacityEngine
    from batchgen.kv_cache.gpu_paged_kv_manager import (
        GPUPagedKVCacheManager,
        GPUPagedKVConfig,
    )

    worker = object.__new__(BatchGenWorker)
    worker.model_context_length = 65355 + 4096
    worker.model_config = None
    worker._kv_capacity_engine = KVCapacityEngine()
    worker._whole_model_decode_graphs_requested = lambda: False
    worker.engine_config = None
    worker.args = types.SimpleNamespace(cuda_graph_max_bucket_size=64)
    config = GPUPagedKVConfig(
        num_layers=1,
        num_pages=4096,
        page_size_tokens=64,
        num_k_heads=1,
        k_head_dim=1,
        num_v_heads=0,
        v_head_dim=0,
        kv_dtype=torch.bfloat16,
    )

    updated = worker._with_cuda_graph_page_table_capacity(config)
    expected_pages = (65355 + 4096 + 63) // 64

    assert updated.cuda_graph_max_pages_per_sequence == expected_pages
    assert updated.cuda_graph_max_slots == 64
    manager = GPUPagedKVCacheManager(config=updated, device="cpu")
    assert (
        manager._gpu_page_table_manager.graph_max_pages_per_sequence
        == expected_pages
    )
    assert manager._gpu_page_table_manager.max_slots == 64


def test_glm5_gpu_kv_config_uses_model_max_for_graph_page_table():
    from batchgen.worker.engine.batchgen_worker import BatchGenWorker
    from batchgen.worker.kv_capacity_engine import KVCapacityEngine
    from batchgen.kv_cache.gpu_paged_kv_manager import GPUPagedKVConfig

    worker = object.__new__(BatchGenWorker)
    worker.model_context_length = None
    worker._kv_capacity_engine = KVCapacityEngine()
    worker._whole_model_decode_graphs_requested = lambda: False
    worker.engine_config = None
    worker.model_config = types.SimpleNamespace(max_position_embeddings=131072)
    worker.args = types.SimpleNamespace(cuda_graph_max_bucket_size=64)
    config = GPUPagedKVConfig(
        num_layers=1,
        num_pages=4096,
        page_size_tokens=64,
        num_k_heads=1,
        k_head_dim=1,
        num_v_heads=0,
        v_head_dim=0,
        kv_dtype=torch.bfloat16,
    )

    updated = worker._with_cuda_graph_page_table_capacity(config)

    assert updated.cuda_graph_max_pages_per_sequence == 2048
    assert updated.cuda_graph_max_slots == 64


def test_glm5_dsa_graph_score_capacity_uses_page_table_capacity():
    from batchgen.models.glm.glm5.cuda_graph_adapter import Glm5CudaGraphAdapter

    primary_page_table = torch.empty(2, 320, dtype=torch.int32)
    aux_page_table = torch.empty(2, 512, dtype=torch.int32)
    assert Glm5CudaGraphAdapter._score_capacity_tokens(
        primary_page_table,
        64,
        aux_page_table,
        64,
        deployment_context_tokens=131072,
    ) == 20480
    assert Glm5CudaGraphAdapter._score_capacity_tokens(
        primary_page_table,
        64,
        aux_page_table,
        64,
        deployment_context_tokens=16889,
    ) == 16889


def test_glm5_composite_fallback_forward_delegates_through_decode_model_forward(monkeypatch):
    from batchgen.worker.engine.batchgen_worker import BatchGenWorker
    from batchgen.models.glm.glm5.cuda_graph_adapter import Glm5CudaGraphAdapter

    original_debug = {
        "glm5_moe_router_mode": "custom",
    }
    seen_debug = {}
    ps = AttnWrapperBase.current_phase_state()

    class FakeModel:
        def __call__(self, input_ids, **kwargs):
            seen_debug.update(ps.batchgen_debug)
            assert kwargs["position_ids"] is ps.position_ids
            assert kwargs["attention_mask"] is ps.attention_mask
            assert kwargs["use_cache"] is False
            return types.SimpleNamespace(
                logits=torch.zeros(input_ids.shape[0], 1, 4)
            )

    monkeypatch.setattr(
        ps,
        "batchgen_debug",
        original_debug,
        raising=False,
    )
    monkeypatch.setattr(ps, "position_ids", object(), raising=False)
    monkeypatch.setattr(ps, "attention_mask", object(), raising=False)

    worker = object.__new__(BatchGenWorker)
    worker.model_name = "zai-org/GLM-5-FP8"
    worker.args = types.SimpleNamespace(enable_cuda_graph=True, disable_cuda_graphs=False)
    worker.model = FakeModel()
    worker._graph = make_graph_state()
    worker._graph.cuda_graph_adapter = Glm5CudaGraphAdapter(
        model_config=types.SimpleNamespace(),
        engine_config=types.SimpleNamespace(),
        world_size=1,
        rank=0,
    )

    from batchgen.worker.decode_engine import eager_decode_model_forward

    deps = types.SimpleNamespace(attn_wrapper_base=AttnWrapperBase, graph_runtime=worker._graph,
                                 model=worker.model)
    out = eager_decode_model_forward(deps, torch.zeros(2, 1, dtype=torch.long))

    assert out.logits.shape == (2, 1, 4)
    assert seen_debug == {"glm5_moe_router_mode": "custom"}
    assert ps.batchgen_debug is original_debug


def test_glm5_whole_graph_uses_eager_when_decode_exceeds_captured_seqlen(
    monkeypatch,
):
    from batchgen.cuda_graph.adapter import BatchState, GraphMode
    from batchgen.models.glm.glm5.cuda_graph_adapter import (
        Glm5CudaGraphAdapter,
        SEGMENT_NAME_WHOLE_MODEL,
    )

    class FakeManager:
        bucketing = BatchSizeBucketing([1, 2, 4])

        def __init__(self):
            self.dropped = []

        def has_bucket_for_all_segments(self, batch_size):
            return True

        def drop_bucket(self, bucket_size):
            self.dropped.append(bucket_size)

    adapter = Glm5CudaGraphAdapter(
        model_config=types.SimpleNamespace(),
        engine_config=types.SimpleNamespace(),
        world_size=1,
        rank=0,
    )
    adapter._ctx = types.SimpleNamespace(
        bucketing=FakeManager.bucketing,
        max_seqlen_cap=8192,
        gpu_kv_manager=object(),
        num_heads=64,
    )
    adapter._whole_model_active = True
    adapter._capture_attempted = True
    adapter._table_sig = ("same",)
    adapter._captured_signatures[(SEGMENT_NAME_WHOLE_MODEL, 1)] = ("sig", 1)
    monkeypatch.setattr(
        adapter, "_table_signature_from_managers", lambda *args, **kwargs: ("same",)
    )
    monkeypatch.setattr(
        adapter, "capture_signature", lambda **kwargs: ("sig", kwargs["bucket"])
    )
    monkeypatch.setattr(
        AttnWrapperBase.current_phase_state(), "max_seqlen", 9000, raising=False
    )

    manager = FakeManager()
    assert not adapter.needs_capture_for_batch(
        manager, max_rank_bsz=1, gpu_kv_manager=object()
    )
    assert manager.dropped == []
    decision = adapter.eligibility(
        BatchState(
            local_bsz=1,
            max_rank_bsz=1,
            rank_token_counts=None,
            cache_seqlens=None,
            position_ids=None,
            max_seqlen=9000,
            cur_batch_sequence_ids=(),
            gpu_kv_manager=None,
            decode_iter=0,
            graph_required=True,
        )
    )
    assert decision.mode is GraphMode.EAGER
    assert decision.bucket == 1
    assert decision.reason == "max_seqlen_exceeds_capture"
    assert decision.span_exceeded == (9000, 8192)
    assert decision.fail_on_eager is False


def test_glm5_whole_graph_keeps_replaying_beyond_8192_context(monkeypatch):
    from batchgen.cuda_graph.adapter import BatchState, GraphMode
    from batchgen.models.glm.glm5.cuda_graph_adapter import (
        Glm5CudaGraphAdapter,
        SEGMENT_NAME_WHOLE_MODEL,
    )

    adapter = Glm5CudaGraphAdapter(
        model_config=types.SimpleNamespace(),
        engine_config=types.SimpleNamespace(),
        world_size=1,
        rank=0,
    )
    adapter._ctx = types.SimpleNamespace(
        bucketing=BatchSizeBucketing([1, 2, 4]),
        max_seqlen_cap=131072,
        gpu_kv_manager=object(),
        num_heads=64,
    )
    adapter._whole_model_active = True
    adapter._captured_signatures[(SEGMENT_NAME_WHOLE_MODEL, 1)] = ("same",)
    monkeypatch.setattr(adapter, "capture_signature", lambda **kwargs: ("same",))
    monkeypatch.setattr(
        AttnWrapperBase.current_phase_state(), "max_seqlen", 9000, raising=False
    )

    decision = adapter.eligibility(
        BatchState(
            local_bsz=1,
            max_rank_bsz=1,
            rank_token_counts=None,
            cache_seqlens=None,
            position_ids=None,
            max_seqlen=9000,
            cur_batch_sequence_ids=(),
            gpu_kv_manager=None,
            decode_iter=0,
            graph_required=True,
        )
    )
    assert decision.mode is GraphMode.WHOLE_MODEL
    assert decision.bucket == 1
    assert decision.reason == "captured"


def test_glm5_whole_graph_missing_bucket_after_capture_uses_eager(monkeypatch):
    from batchgen.cuda_graph.adapter import BatchState, GraphMode
    from batchgen.models.glm.glm5.cuda_graph_adapter import (
        Glm5CudaGraphAdapter,
        SEGMENT_NAME_WHOLE_MODEL,
    )

    class FakeManager:
        bucketing = BatchSizeBucketing([1, 2, 4])

        def has_bucket_for_all_segments(self, batch_size):
            bucket = self.bucketing.get_padded_size(batch_size)
            return bucket == 1

    adapter = Glm5CudaGraphAdapter(
        model_config=types.SimpleNamespace(),
        engine_config=types.SimpleNamespace(),
        world_size=1,
        rank=0,
    )
    adapter._ctx = types.SimpleNamespace(
        bucketing=FakeManager.bucketing,
        max_seqlen_cap=8192,
        gpu_kv_manager=object(),
        num_heads=64,
    )
    adapter._whole_model_active = True
    adapter._capture_attempted = True
    adapter._table_sig = ("same",)
    adapter._captured_signatures[(SEGMENT_NAME_WHOLE_MODEL, 1)] = ("same",)
    monkeypatch.setattr(
        adapter, "_table_signature_from_managers", lambda *args, **kwargs: ("same",)
    )
    monkeypatch.setattr(adapter, "capture_signature", lambda **kwargs: ("same",))
    monkeypatch.setattr(
        AttnWrapperBase.current_phase_state(), "max_seqlen", 100, raising=False
    )

    assert not adapter.needs_capture_for_batch(
        FakeManager(), max_rank_bsz=3, gpu_kv_manager=object()
    )
    decision = adapter.eligibility(
        BatchState(
            local_bsz=3,
            max_rank_bsz=3,
            rank_token_counts=None,
            cache_seqlens=None,
            position_ids=None,
            max_seqlen=100,
            cur_batch_sequence_ids=(),
            gpu_kv_manager=None,
            decode_iter=0,
            graph_required=False,
        )
    )
    assert decision.mode is GraphMode.EAGER
    assert decision.bucket == 4
    assert decision.reason == "bucket_not_captured"


def test_glm5_setup_cuda_graphs_captures_all_configured_whole_model_buckets(
    monkeypatch,
):
    from batchgen.worker.engine.batchgen_worker import BatchGenWorker
    import batchgen.cuda_graph as cuda_graph_module
    import batchgen.models.glm.glm5.cuda_graph_segments as dsa_segments
    import batchgen.models.glm.glm5.layer_cuda_graph_segments as layer_segments_module
    import batchgen.models.glm.glm5.reuse_topk_segment as reuse_segments
    import batchgen.models.glm.glm5.whole_model_cuda_graph_segments as whole_segments
    from batchgen.models.glm.glm5.cuda_graph_adapter import Glm5CudaGraphAdapter

    class FakeManager:
        instances = []

        def __init__(self, bucketing, device):
            self.bucketing = bucketing
            self.device = device
            self.captured = []
            self._segments = {}
            FakeManager.instances.append(self)

        def register_segment(self, name, segment):
            self._segments[name] = segment
            self.segment = segment

        def warmup_and_capture_buckets(self, bucket_sizes):
            self.captured.extend(int(bucket) for bucket in bucket_sizes)

        def has_bucket_for_all_segments(self, batch_size):
            bucket = self.bucketing.get_padded_size(batch_size)
            return bucket in self.captured

        def get_capture_stats(self):
            return {"total_capture_time_ms": 0.0}

    class FakeWholeSegment:
        instances = []

        def __init__(self, **kwargs):
            self.capture_inputs = []
            self.max_seqlen = kwargs["max_seqlen"]
            self.kwargs = kwargs
            FakeWholeSegment.instances.append(self)

        def set_capture_inputs(self, **inputs):
            self.capture_inputs.append(inputs)

    class FakeKVManager:
        def __init__(self):
            # kv_dtype: the worker reads the aux pool's dtype to size the aux
            # KV staging stream (bf16 AoS here, matching k_cache below).
            self.config = types.SimpleNamespace(
                page_size_tokens=64, kv_dtype=torch.bfloat16
            )
            self.storage = torch.empty(4, 8, dtype=torch.int32)
            self.k_cache = torch.empty(2, 1, 64, 1, 4, dtype=torch.bfloat16)

        def ensure_cuda_graph_page_table(self, _sequence_ids):
            return None

        def get_cuda_graph_page_table_storage(self):
            return self.storage

        def get_kv_tensors(self):
            return self.k_cache, None

        def resolve_physical_layer(self, layer_idx):
            return layer_idx

    class FakeIndexer:
        rope_head_dim = 4
        index_topk = 8

        def rotary_emb(self, _dummy, seq_len):
            return torch.empty(seq_len, 1), torch.empty(seq_len, 1)

    class FakeWrapper:
        def __init__(self, *, has_indexer=True):
            self.module = types.SimpleNamespace(
                indexer=FakeIndexer() if has_indexer else None,
                num_heads=64,
            )
            self._fp8_absorb_weights = object()
            self._fp8_qkv_a_proj = object()
            self._fp8_qkv_a_scale = object()
            self._fused_wqb_weights = object() if has_indexer else None
            self._indexer_cuda_module = object() if has_indexer else None

        def initialize_fused_kernels(self):
            raise AssertionError("shared layer must not initialize indexer kernels")

    class FakeLayer:
        def __init__(self, *, has_indexer=True):
            self.self_attn = FakeWrapper(has_indexer=has_indexer)
            self.mlp = None

    bucket_inputs = []
    reuse_segment_kwargs = []
    full_segment_kwargs = []
    monkeypatch.setattr(cuda_graph_module, "CUDAGraphManager", FakeManager)
    monkeypatch.setattr(
        dsa_segments,
        "Glm5FullDsaAttnSegment",
        lambda **kwargs: full_segment_kwargs.append(kwargs) or object(),
    )
    monkeypatch.setattr(
        layer_segments_module,
        "Glm5DecoderLayerGraphSegment",
        lambda **_kwargs: object(),
    )
    monkeypatch.setattr(
        reuse_segments,
        "Glm5ReuseTopkAttnSegment",
        lambda **kwargs: reuse_segment_kwargs.append(kwargs) or object(),
    )
    monkeypatch.setattr(whole_segments, "Glm5WholeModelSegment", FakeWholeSegment)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *args, **kwargs: None)
    import torch.distributed as dist

    monkeypatch.setattr(dist, "barrier", lambda *args, **kwargs: None)

    from batchgen.models.glm.glm5.Parallel_Strategy_Manager import (
        GLM5ParallelStrategyManager,
    )

    worker = object.__new__(BatchGenWorker)
    worker.rank = 0
    worker.parallel_manager = object.__new__(GLM5ParallelStrategyManager)
    worker.world_size = 2
    worker.model_name = "zai-org/GLM-5-FP8"
    worker.args = types.SimpleNamespace(
        cuda_graph_max_bucket_size=8,
        cuda_graph_num_buckets=4,
    )
    worker.model_config = types.SimpleNamespace(max_position_embeddings=512, index_topk=8)
    worker.engine_config = types.SimpleNamespace()
    worker.global_batch = None
    worker.torch_device = torch.device("cpu")
    worker._debug_state_values = None
    worker.model = types.SimpleNamespace(
        model=types.SimpleNamespace(
            layers=[FakeLayer(), FakeLayer(has_indexer=False)],
        ),
        config=types.SimpleNamespace(vocab_size=16, hidden_size=4),
        vocab_size=16,
    )
    worker.core_engine = types.SimpleNamespace()
    # Wave 2: the decode batch sizing is DecodeRuntimeState's (no worker mirror).
    from batchgen.worker.decode_state import DecodeRuntimeState

    decode_state = DecodeRuntimeState()
    decode_state.update_batch_sizing(
        local_batch_size=2,
        max_rank_batch_size=2,
        rank_token_counts=torch.tensor([2, 2], dtype=torch.int64),
    )
    worker._graph = make_graph_state()
    adapter = Glm5CudaGraphAdapter(
        model_config=worker.model_config,
        engine_config=worker.engine_config,
        world_size=2,
        rank=0,
    )
    adapter._table_signature = lambda _ctx: ("sig",)
    real_bind = adapter.bind_capture_inputs

    def spy_bind(segment, bucket, setup_ctx):
        bucket_inputs.append(bucket)
        return real_bind(segment, bucket, setup_ctx)

    adapter.bind_capture_inputs = spy_bind
    worker._graph.cuda_graph_adapter = adapter
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "cur_batch", [10, 11], raising=False)
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "max_seqlen", 128, raising=False)

    gpu_manager = types.SimpleNamespace(
        primary=FakeKVManager(),
        auxiliary=FakeKVManager(),
    )

    # Wave 2: the capture loop is GraphRuntime.setup_cuda_graphs, which the
    # worker's _warmup_cuda_graphs calls with its ladder, its decode state and
    # its capture binders; the configured ladder here is the flags' (8, 4).
    from batchgen.cuda_graph.buckets import generate_bucket_sizes

    from batchgen.worker.engine.batchgen_worker import (
        _bind_graph_capture_kv_manager, _bind_graph_capture_kv_managers,
    )

    worker._graph.setup_cuda_graphs(
        gpu_manager,
        model_name=worker.model_name, args=worker.args, torch_device=worker.torch_device,
        model_config=worker.model_config, model=worker.model, core_engine=worker.core_engine,
        rank=worker.rank, world_size=worker.world_size,
        decode_state=decode_state, engine_config=worker.engine_config,
        cur_batch=(10, 11), current_max_seqlen=128, deployment_context_tokens=128, debug_values=None,
        decode_graph_bucket_sizes=lambda: generate_bucket_sizes(8, 4),
        max_decode_rank_bsz=lambda: 2,
        bind_graph_capture_kv_manager=_bind_graph_capture_kv_manager,
        bind_graph_capture_kv_managers=_bind_graph_capture_kv_managers,
        record_decode_graph_capture=worker._graph.record_capture,
    )
    assert worker._graph.decode_graph_captures == 1
    # Largest-first: the biggest bucket primes the shared graph pool and
    # allocates the max-bucket DSA static base that smaller buckets view.
    expected_buckets = [8, 4, 2, 1]
    capture_manager = FakeManager.instances[-1]
    assert capture_manager.captured == expected_buckets
    assert bucket_inputs == expected_buckets
    assert len(reuse_segment_kwargs) == 1
    assert reuse_segment_kwargs[0]["wrapper"].module.indexer is None
    # The deployment context (128) exceeds
    # index_topk (8), so neither segment family is specialized all_short.
    assert len(full_segment_kwargs) == 1
    assert full_segment_kwargs[0]["all_short"] is False
    assert reuse_segment_kwargs[0]["all_short"] is False
    assert adapter._all_short is False
    # The aux staging stream takes the aux pool's dtype (bf16 for an AoS pool).
    assert FakeWholeSegment.instances[-1].kwargs["aux_kv_staging_dtype"] is torch.bfloat16
    assert adapter._capture_attempted
    assert adapter._table_sig == ("sig",)


def test_glm5_release_whole_model_graph_state_resets_graph_and_adapter():
    from batchgen.worker.engine.batchgen_worker import BatchGenWorker
    from batchgen.models.glm.glm5.cuda_graph_adapter import Glm5CudaGraphAdapter

    class FakeBucketing:
        bucket_sizes = [4, 8]

    class FakeManager:
        bucketing = FakeBucketing()

        def __init__(self):
            self.dropped = []

        def drop_bucket(self, bucket_size):
            self.dropped.append(bucket_size)

    worker = object.__new__(BatchGenWorker)
    manager = FakeManager()
    adapter = Glm5CudaGraphAdapter(
        model_config=types.SimpleNamespace(),
        engine_config=types.SimpleNamespace(),
        world_size=1,
        rank=0,
    )
    adapter._whole_model_active = True
    adapter._table_sig = ("old",)
    worker.torch_device = torch.device("cpu")
    worker._graph = make_graph_state()
    worker._graph.cuda_graph_manager = manager
    worker._graph.whole_model_segment = object()
    worker._graph.whole_model_bucketing = FakeBucketing()
    worker._graph.whole_model_graph = True
    worker._graph.cuda_graph_adapter = adapter

    worker._release_stale_whole_model_graph_state(empty_cuda_cache=False)

    assert manager.dropped == [4, 8]
    assert worker._graph.cuda_graph_manager is None
    assert worker._graph.whole_model_segment is None
    assert worker._graph.whole_model_bucketing is None
    assert not worker._graph.whole_model_graph
    assert not adapter._whole_model_active
    assert adapter._table_sig is None


def test_glm5_layer_signature_uses_stable_page_table_storage():
    from batchgen.models.glm.glm5.cuda_graph_adapter import Glm5CudaGraphAdapter

    class FakeManager:
        def __init__(self, storage):
            self.storage = storage

        def get_cuda_graph_page_table_storage(self):
            return self.storage

        def get_cuda_graph_page_table(self):
            raise RuntimeError("active graph table is invalid")

    primary = FakeManager(torch.empty(4, 8, dtype=torch.int32))
    aux = FakeManager(torch.empty(4, 9, dtype=torch.int32))
    gpu_manager = types.SimpleNamespace(primary=primary, auxiliary=aux)

    signature = Glm5CudaGraphAdapter._table_signature_from_managers(gpu_manager)

    assert signature[0][0] == primary.storage.data_ptr()
    assert signature[0][1] == (4, 8)
    assert signature[1][0] == aux.storage.data_ptr()
    assert signature[1][1] == (4, 9)


def test_glm5_deep_free_resets_segmented_graph_capture_attempts(monkeypatch):
    from batchgen.worker.engine.batchgen_worker import BatchGenWorker
    from batchgen.models.glm.glm5.cuda_graph_adapter import Glm5CudaGraphAdapter

    class FakeModel:
        pass

    adapter = Glm5CudaGraphAdapter(
        model_config=types.SimpleNamespace(),
        engine_config=types.SimpleNamespace(),
        world_size=1,
        rank=0,
    )
    adapter._whole_model_active = True
    adapter._failed_buckets = {64}
    adapter._table_sig = object()
    adapter._unavailable_reason = "stale"

    worker = object.__new__(BatchGenWorker)
    worker.rank = 0
    worker.model = FakeModel()
    worker.torch_device = torch.device("cpu")
    from unittest.mock import Mock

    worker.parallel_manager = types.SimpleNamespace(holds_instance=lambda phase: False,
                                                     release_class_level_buffers=Mock())
    worker._phase_runtime = Mock(phase_mem_switch_index=0)
    worker._step_observability_engine = Mock()
    worker._decode_phase_context = Mock()
    worker._spec_runtime = None
    worker._prefill_engine = Mock()
    worker._graph = make_graph_state()
    worker._graph.cuda_graph_manager = object()
    worker._graph.cuda_graph_adapter = adapter
    worker._graph.whole_model_segment = object()
    worker._graph.whole_model_bucketing = object()
    worker._graph.whole_model_graph = True
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    worker.deep_free_model_memory()

    assert worker.model is None
    assert worker._graph.cuda_graph_manager is None
    assert worker._graph.whole_model_segment is None
    assert worker._graph.whole_model_bucketing is None
    assert not worker._graph.whole_model_graph
    assert not adapter._whole_model_active
    # Releasing a context preserves failed buckets until full adapter teardown.
    assert adapter._failed_buckets == {64}
    assert adapter._table_sig is None
    assert adapter._unavailable_reason is None
    adapter.release_all(manager=None)
    assert adapter._failed_buckets == set()
    # Both Phase-C segmented and E2-c GLM-5/K2.5 fields are gone from GraphRuntime.
    for name in (
        "glm5_whole_model_graph",
        "glm5_whole_model_graph_failed_buckets",
        "glm5_whole_model_graph_signature",
        "glm5_whole_model_graph_unavailable_reason",
        "k25_whole_model_graph",
        "glm5_moe_cuda_graph_manager",
        "glm5_layer_cuda_graph_manager",
    ):
        assert not hasattr(worker._graph, name), name


def test_glm5_graph_path_log_default_skips_hot_path_state(monkeypatch):
    from batchgen.models.glm.glm5.cuda_graph_adapter import Glm5CudaGraphAdapter

    class RankCountsSentinel:
        @property
        def shape(self):
            raise AssertionError("rank_counts must not be touched when path log is off")

        def detach(self):
            raise AssertionError("rank_counts must not be copied to CPU")

    ps = AttnWrapperBase.current_phase_state()
    monkeypatch.setattr(ps, "batchgen_debug", None, raising=False)
    # Retired env var must not activate hot-path logging.
    monkeypatch.setenv("BATCHGEN_GLM5_GRAPH_PATH_LOG", "1")

    adapter = Glm5CudaGraphAdapter(
        model_config=types.SimpleNamespace(),
        engine_config=types.SimpleNamespace(),
        world_size=1,
        rank=0,
    )
    monkeypatch.setattr(
        adapter,
        "eligibility",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("state check")),
    )

    adapter.on_decode_step_pre_forward(
        manager=None,
        local_bsz=1,
        max_rank_bsz=1,
        rank_counts=RankCountsSentinel(),
        gpu_kv_manager=object(),
        decode_iter=7,
        rank=0,
        graph_required=False,
    )


def test_glm5_graph_path_state_reports_over_bucket_eager():
    from batchgen.cuda_graph.adapter import BatchState, GraphMode
    from batchgen.models.glm.glm5.cuda_graph_adapter import Glm5CudaGraphAdapter

    adapter = Glm5CudaGraphAdapter(
        model_config=types.SimpleNamespace(),
        engine_config=types.SimpleNamespace(),
        world_size=1,
        rank=0,
    )
    adapter._ctx = types.SimpleNamespace(
        bucketing=BatchSizeBucketing([1, 2]),
        max_seqlen_cap=8192,
        gpu_kv_manager=object(),
        num_heads=64,
    )
    adapter._whole_model_active = True

    decision = adapter.eligibility(
        BatchState(
            local_bsz=3,
            max_rank_bsz=3,
            rank_token_counts=None,
            cache_seqlens=None,
            position_ids=None,
            max_seqlen=100,
            cur_batch_sequence_ids=(),
            gpu_kv_manager=None,
            decode_iter=0,
            graph_required=False,
        )
    )
    assert decision.mode is GraphMode.EAGER
    assert decision.bucket is None
    assert decision.reason == "over_bucket"


def test_glm5_whole_model_segment_composes_decoder_layer_segments():
    from batchgen.models.glm.glm5.whole_model_cuda_graph_segments import (
        Glm5WholeModelSegment,
    )

    hidden_size = 4
    vocab_size = 5

    class FakeEmbedding:
        def __call__(self, input_ids):
            return input_ids.to(torch.bfloat16).unsqueeze(-1).repeat(1, 1, hidden_size)

    class FakeNorm:
        def __call__(self, hidden_states):
            return hidden_states

    class FakeLmHead:
        def __call__(self, hidden_states):
            logits = hidden_states.new_zeros(
                hidden_states.shape[0],
                hidden_states.shape[1],
                vocab_size,
            )
            logits[..., :hidden_size] = hidden_states
            return logits

    class FakeLayer:
        def __init__(self, layer_idx):
            self.layer_idx = layer_idx
            self.hidden_size = hidden_size
            self.self_attn = types.SimpleNamespace(
                module=types.SimpleNamespace(
                    kv_lora_rank=2,
                    qk_rope_head_dim=1,
                    indexer=types.SimpleNamespace(index_head_dim=2, index_topk=4),
                )
            )

        def __call__(self, *args, **kwargs):
            raise AssertionError("whole-model graph should use layer segments directly")

    class FakeLayerSegment:
        WRITES_AUX_HOST_KV = True

        def set_host_kv_staging(self, *, key=None, aux_key=None, aux_scale=None):
            self.key = key
            self.aux_key = aux_key

        # All fake layers share one buffer set per variant, exactly as the
        # worker's shared_dsa_buffers / shared_reuse_buffers do, so the hoisted
        # row-validity prologue must run once per variant, not once per layer.
        def __init__(self, value, variant="full", buffers_id=0):
            self.value = value
            self.calls = 0
            self.setup_bucket = None
            self.release_bucket = None
            self.variant = variant
            self.buffers_id = buffers_id
            self.prologue_calls = []
            self.row_validity_ready = []
            self.residual_in = []
            self.defer_flags = []

        def setup_static_buffers(self, bucket_size):
            self.setup_bucket = bucket_size

        def release_static_buffers(self, bucket_size):
            self.release_bucket = bucket_size

        def row_validity_prologue_key(self, bucket_size):
            return (self.variant, self.buffers_id)

        def run_row_validity_prologue(self, bucket_size, **kwargs):
            self.prologue_calls.append((bucket_size, kwargs))

        # The paged-MQA step-prologue hoist (same driver contract as the
        # row-validity hoist above): a fake layer never scores, so its key is
        # ``None`` and the driver skips it -- but the attributes must exist,
        # because the driver fails closed on segments that lack them.
        selects_top_k = True

        def paged_mqa_prep_key(self, bucket_size):
            return None

        def run_paged_mqa_prep(self, bucket_size, **kwargs):
            raise AssertionError(
                "run_paged_mqa_prep must not be called for a None key"
            )

        def forward(
            self,
            *,
            hidden_states,
            row_validity_ready=False,
            residual=None,
            defer_residual_add=False,
            **kwargs,
        ):
            # The per-layer segment composition contract: the driver chains the
            # layers in the DEFERRED-ADD form. Each layer is handed the carried
            # residual (``None`` only for the first layer, whose input is the
            # embedding) and hands back ``residual`` and ``hidden_states``
            # unsummed, so the next layer's input_layernorm absorbs the add and
            # the driver owes exactly one standalone add after the last layer.
            # Mixing conventions mid-chain would drop a residual, so a fake
            # layer that silently accepted either form would let the driver
            # regress to a per-layer add with every assertion still green.
            assert defer_residual_add is True, (
                "the whole-model driver must defer every layer's residual add; "
                f"layer with value {self.value} got defer_residual_add="
                f"{defer_residual_add!r}"
            )
            self.row_validity_ready.append(row_validity_ready)
            self.defer_flags.append(defer_residual_add)
            self.residual_in.append(None if residual is None else residual.clone())
            self.calls += 1
            rows = hidden_states.shape[0]
            # ``hidden_states`` is the previous layer's mlp_output when a
            # residual is carried, so this layer's own residual stream is the
            # sum the real layer forms inside its input-norm launch.
            self.key.fill_(self.value)
            self.aux_key.fill_(self.value)
            stream = hidden_states if residual is None else residual + hidden_states
            return {
                # The unsummed halves, exactly as the real segment returns them
                # under ``defer_residual_add``.
                "hidden_states": torch.full_like(stream, self.value),
                "residual": stream,
                "primary_k_tensor": torch.full(
                    (rows, 1, 1, 3),
                    self.value,
                    dtype=torch.bfloat16,
                ),
                "indexer_k_tensor": torch.full(
                    (rows, 1, 1, 2),
                    self.value,
                    dtype=torch.bfloat16,
                ),
            }

    layers = [FakeLayer(0), FakeLayer(1)]
    model = types.SimpleNamespace(
        model=types.SimpleNamespace(
            layers=layers,
            embed_tokens=FakeEmbedding(),
            norm=FakeNorm(),
        ),
        lm_head=FakeLmHead(),
    )
    layer_segments = [FakeLayerSegment(1), FakeLayerSegment(2)]
    segment = Glm5WholeModelSegment(
        model=model,
        device=torch.device("cpu"),
        world_size=2,
        max_pages_per_seq=1,
        max_aux_pages_per_seq=1,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        max_bucket_size=2,
        max_seqlen=16,
        layer_segments=layer_segments,
    )

    specs = segment.get_static_input_specs(2)
    assert "num_valid_tokens" in specs
    assert not any("flashmla" in name for name in specs), sorted(specs)

    segment.setup_static_buffers(2)
    outputs = segment.forward(
        input_ids=torch.tensor([[1], [2]], dtype=torch.long),
        cache_seqlens=torch.tensor([4, 5], dtype=torch.int32),
        position_ids=torch.tensor([[3], [4]], dtype=torch.long),
        primary_slot_indices=torch.tensor([0, 1], dtype=torch.int32),
        aux_slot_indices=torch.tensor([0, 1], dtype=torch.int32),
        rank_token_counts=torch.tensor([2, 2], dtype=torch.int64),
        num_valid_tokens=torch.tensor([2], dtype=torch.int32),
    )

    assert [layer_segment.calls for layer_segment in layer_segments] == [1, 1]
    assert [layer_segment.setup_bucket for layer_segment in layer_segments] == [2, 2]
    # Both fake layers share one buffer set, so the hoisted row-validity
    # prologue runs on the FIRST layer only, and both layers then run with
    # row_validity_ready=True.
    assert [len(ls.prologue_calls) for ls in layer_segments] == [1, 0]
    assert [ls.row_validity_ready for ls in layer_segments] == [[True], [True]]
    # Every layer runs in the deferred-add form; layer 0 opens the chain with
    # no carried residual and layer 1 is handed layer 0's residual (the
    # embedding, 1 and 2) rather than a pre-summed hidden state. The logits
    # below then pin the ONE standalone add the driver still owes after the
    # last layer: without it they would read the bare mlp_output.
    assert [ls.defer_flags for ls in layer_segments] == [[True], [True]]
    assert layer_segments[0].residual_in == [None]
    assert layer_segments[1].residual_in[0].squeeze(1).tolist() == [
        [1.0] * hidden_size,
        [2.0] * hidden_size,
    ]
    prologue_bucket, prologue_kwargs = layer_segments[0].prologue_calls[0]
    assert prologue_bucket == 2
    assert sorted(prologue_kwargs) == [
        "aux_slot_indices",
        "cache_seqlens",
        "num_valid_tokens",
        "position_ids",
        "primary_slot_indices",
    ]
    assert outputs["logits"][0, :hidden_size].tolist() == [4.0, 4.0, 4.0, 4.0]
    assert outputs["logits"][1, :hidden_size].tolist() == [5.0, 5.0, 5.0, 5.0]
    assert segment.primary_kv_offload_buffers[1]["key"][0, 0, 0, 0].item() == 2.0
    assert segment.aux_kv_offload_buffers[1]["key"][0, 0, 0, 0].item() == 2.0
    segment.release_static_buffers(2)
    assert [layer_segment.release_bucket for layer_segment in layer_segments] == [2, 2]
    assert segment._kv_buffers is None
    assert segment._aux_kv_buffers is None
    assert segment._kv_key_buffer is None
    assert segment._aux_kv_key_buffer is None
    assert segment.primary_kv_offload_buffers is None
    assert segment.aux_kv_offload_buffers is None


def test_glm5_prefill_indexer_kv_uses_legacy_dynamic_max_seqlen(monkeypatch):
    ps = AttnWrapperBase.current_phase_state()
    monkeypatch.setattr(ps, "prepack_mode", True)
    monkeypatch.setattr(ps, "position_ids", torch.tensor([[0, 1, 2]], dtype=torch.int64))
    monkeypatch.setattr(ps, "prepack_cu_seqlens", torch.tensor([0, 3], dtype=torch.int32))
    monkeypatch.setattr(ps, "prepack_max_seqlen", 4096)
    monkeypatch.setattr(ps, "prepack_num_sequences", 1)
    wrapper = object.__new__(GLM5AttnWrapper)
    wrapper.layer_idx = 0
    wrapper.weight_dequant_scale = None

    seen = {}

    class FakeIndexer:
        def compute_indexer_kv(
            self, hidden_states, *, positions, max_seqlen=None,
            apply_hadamard=True,
        ):
            assert hidden_states.shape == (1, 3, 4)
            assert positions.tolist() == [[0, 1, 2]]
            assert max_seqlen is None
            seen["apply_hadamard"] = apply_hadamard
            return torch.zeros(1, 3, 1, 128)

    class FakeModule:
        indexer = FakeIndexer()

        def prefill_attn_w8a16_prepacked(
            self,
            hidden_states_2d,
            position_ids,
            prepack_cu_seqlens,
            prepack_max_seqlen,
            prepack_num_sequences,
            weight_dequant_scale,
            sequence_lengths=None,
        ):
            assert prepack_max_seqlen == 4096
            return torch.zeros_like(hidden_states_2d), torch.zeros(3, 1, 576)

    wrapper.module = FakeModule()
    # Prefill resolves the indexer Hadamard off the aux host view's page
    # format; a bf16 AoS indexer profile keeps the rotation.
    aux_view = types.SimpleNamespace(is_page_split=False)
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "host_paged_kv_worker_view_aux",
        aux_view,
    )
    monkeypatch.setattr(
        AttnWrapperBase.current_phase_state(),
        "host_paged_kv_worker_view_aux",
        aux_view,
    )
    monkeypatch.setattr(GLM5AttnWrapper, "_offload_prepacked_indexer_kv", lambda self, kv: None)
    monkeypatch.setattr(GLM5AttnWrapper, "_offload_prepacked_kv", lambda self, kv: None)

    attn_output, _, _ = wrapper._forward_prefill(torch.ones(1, 3, 4))

    assert attn_output.shape == (1, 3, 4)
    assert seen["apply_hadamard"] is True


def test_glm5_prefill_requires_indexer_and_prepack_mode(monkeypatch):
    ps = AttnWrapperBase.current_phase_state()
    monkeypatch.setattr(ps, "prepack_mode", True)
    monkeypatch.setattr(ps, "position_ids", torch.tensor([[0, 1]], dtype=torch.int64))
    monkeypatch.setattr(ps, "prepack_cu_seqlens", torch.tensor([0, 2], dtype=torch.int32))
    monkeypatch.setattr(ps, "prepack_max_seqlen", 2)
    monkeypatch.setattr(ps, "prepack_num_sequences", 1)
    wrapper = object.__new__(GLM5AttnWrapper)
    wrapper.layer_idx = 0
    wrapper.weight_dequant_scale = None

    class NoIndexerModule:
        def prefill_attn_w8a16_prepacked(
            self,
            hidden_states_2d,
            position_ids,
            prepack_cu_seqlens,
            prepack_max_seqlen,
            prepack_num_sequences,
            weight_dequant_scale,
            sequence_lengths=None,
        ):
            return torch.zeros_like(hidden_states_2d), torch.zeros(2, 1, 576)

    wrapper.module = NoIndexerModule()

    with pytest.raises(RuntimeError, match="requires indexer KV"):
        wrapper._forward_prefill(torch.ones(1, 2, 4))

    monkeypatch.setattr(ps, "prepack_mode", False)
    with pytest.raises(RuntimeError, match="requires prepack_mode"):
        wrapper._forward_prefill(torch.ones(1, 2, 4))


def test_glm5_prefill_indexer_offload_requires_aux_host_view(monkeypatch):
    wrapper = object.__new__(GLM5AttnWrapper)
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "host_paged_kv_worker_view_aux", None)

    with pytest.raises(RuntimeError, match="auxiliary host KV worker view is required"):
        wrapper._offload_prepacked_indexer_kv(torch.zeros(2, 1, 128))


def test_glm5_prefill_offloads_packed_primary_and_indexer_once(monkeypatch):
    class DummyTask:
        pass

    class DummyView:
        def __init__(self):
            self.calls = []

        def async_offload_packed_layer_kv_to_host(self, **kwargs):
            self.calls.append(kwargs)
            return DummyTask()

    primary_view = DummyView()
    auxiliary_view = DummyView()
    ps = AttnWrapperBase.current_phase_state()
    monkeypatch.setattr(ps, "prepack_seq_lengths", [2, 1, 3])
    monkeypatch.setattr(ps, "prepack_num_sequences", 3)
    monkeypatch.setattr(ps, "cur_batch", [101, 202, 303])
    monkeypatch.setattr(ps, "host_paged_kv_worker_view_aux", auxiliary_view)
    wrapper = object.__new__(GLM5AttnWrapper)
    wrapper.layer_idx = 7
    wrapper.core_engine = types.SimpleNamespace(
        host_paged_kv_worker_view=primary_view
    )

    monkeypatch.setattr(AttnWrapperBase, "pending_prefill_offload_tasks", [])
    monkeypatch.setattr(AttnWrapperBase, "pending_prefill_offload_tensors", [])
    monkeypatch.setattr(
        AttnWrapperBase, "pending_prefill_offload_layer_idx", None
    )
    monkeypatch.setattr(
        torch.cuda,
        "Event",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Python producer event must not be created")
        ),
    )

    wrapper._offload_prepacked_indexer_kv(torch.zeros(6, 1, 128))
    wrapper._offload_prepacked_kv(torch.zeros(6, 576))

    assert len(auxiliary_view.calls) == 1
    assert len(primary_view.calls) == 1
    assert auxiliary_view.calls[0]["sequence_ids"] == [101, 202, 303]
    assert auxiliary_view.calls[0]["sequence_lengths"] == [2, 1, 3]
    assert auxiliary_view.calls[0]["k_tensor"].shape == (6, 1, 128)
    assert primary_view.calls[0]["sequence_ids"] == [101, 202, 303]
    assert primary_view.calls[0]["sequence_lengths"] == [2, 1, 3]
    assert primary_view.calls[0]["k_tensor"].shape == (6, 1, 576)
    assert len(AttnWrapperBase.pending_prefill_offload_tasks) == 2
    assert len(AttnWrapperBase.pending_prefill_offload_tensors) == 2


def test_glm5_prefill_packed_offload_rejects_metadata_mismatch(monkeypatch):
    ps = AttnWrapperBase.current_phase_state()
    monkeypatch.setattr(ps, "prepack_seq_lengths", [2, 1])
    monkeypatch.setattr(ps, "cur_batch", [101, 202])
    wrapper = object.__new__(GLM5AttnWrapper)
    wrapper.layer_idx = 7
    wrapper.core_engine = types.SimpleNamespace(
        host_paged_kv_worker_view=object()
    )

    with pytest.raises(RuntimeError, match="primary KV token count mismatch"):
        wrapper._offload_prepacked_kv(torch.zeros(4, 576))


def test_prefill_offload_lifetime_retires_previous_layer(monkeypatch):
    class DummyTask:
        def __init__(self):
            self.waited = False

        def wait(self):
            self.waited = True

    task = DummyTask()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(AttnWrapperBase, "pending_prefill_offload_tasks", [task])
    monkeypatch.setattr(AttnWrapperBase, "pending_prefill_offload_tensors", [torch.zeros(1)])
    monkeypatch.setattr(AttnWrapperBase, "pending_prefill_offload_layer_idx", 3)

    retired = AttnWrapperBase.retire_pending_prefill_offloads_before_layer(
        4,
        device=torch.device("cpu"),
    )

    assert retired == 1
    assert task.waited
    assert AttnWrapperBase.pending_prefill_offload_tasks == []
    assert AttnWrapperBase.pending_prefill_offload_tensors == []
    assert AttnWrapperBase.pending_prefill_offload_layer_idx is None


def test_prefill_offload_retirement_does_not_synchronize_device(monkeypatch):
    class DummyTask:
        def wait(self):
            return None

    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("device-wide synchronization is redundant")
        ),
    )
    monkeypatch.setattr(
        AttnWrapperBase, "pending_prefill_offload_tasks", [DummyTask()]
    )
    monkeypatch.setattr(
        AttnWrapperBase, "pending_prefill_offload_tensors", [torch.zeros(1)]
    )
    monkeypatch.setattr(
        AttnWrapperBase, "pending_prefill_offload_layer_idx", 3
    )

    assert AttnWrapperBase.retire_pending_prefill_offloads(
        device=torch.device("cuda:0")
    ) == 1


def test_prefill_offload_lifetime_keeps_current_layer_refs(monkeypatch):
    class DummyTask:
        def __init__(self):
            self.waited = False

        def wait(self):
            self.waited = True

    task = DummyTask()
    tensor = torch.zeros(1)
    monkeypatch.setattr(AttnWrapperBase, "pending_prefill_offload_tasks", [task])
    monkeypatch.setattr(AttnWrapperBase, "pending_prefill_offload_tensors", [tensor])
    monkeypatch.setattr(AttnWrapperBase, "pending_prefill_offload_layer_idx", 4)

    retired = AttnWrapperBase.retire_pending_prefill_offloads_before_layer(
        4,
        device=torch.device("cpu"),
    )

    assert retired == 0
    assert not task.waited
    assert AttnWrapperBase.pending_prefill_offload_tasks == [task]
    assert AttnWrapperBase.pending_prefill_offload_tensors == [tensor]
    assert AttnWrapperBase.pending_prefill_offload_layer_idx == 4


def test_max_decode_rank_bsz_env_name_mismatch_raises(monkeypatch):
    worker_mod = pytest.importorskip("batchgen.worker.engine.batchgen_worker")
    fake = types.SimpleNamespace(
        engine_config=types.SimpleNamespace(
            Module_Batching_Config=types.SimpleNamespace(
                MoE_decoding_micro_batch_size=0
            )
        ),
        args=None,
        _kv_capacity_engine=worker_mod.KVCapacityEngine(),
        _phase_runtime=types.SimpleNamespace(
            server_layout=types.SimpleNamespace(
                decode=types.SimpleNamespace(attention=types.SimpleNamespace(group_size=1))
            )
        ),
        _whole_model_decode_graphs_requested=lambda: False,
    )
    monkeypatch.setenv("BATCHGEN_MAX_DECODE_RANK_BSZ", "128")
    monkeypatch.setenv("BATCHGEN_MAX_RANK_BSZ", "160")
    with pytest.raises(RuntimeError, match="must match"):
        worker_mod.BatchGenWorker._max_decode_rank_bsz(fake)

    monkeypatch.setenv("BATCHGEN_MAX_RANK_BSZ", "128")
    assert worker_mod.BatchGenWorker._max_decode_rank_bsz(fake) > 0
