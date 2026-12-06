"""Unit tests for HY4-A49B distributed host-weight store builder and capabilities."""

from __future__ import annotations

import json
import types
from pathlib import Path

import torch
from safetensors.torch import save_file

from batchgen.models.composition import get_model_launch_capabilities
from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.models.hy.hy_v4.hy_v4_initializer import _HyV4HostPlanner
from batchgen.models.hy.hy_v4.hy_v4_parameter_server import _build_skeleton
from batchgen.models.hy.hy_v4.hy_v4_publication import build_publication_manifest
from batchgen.models.hy.hy_v4.store_builder import (
    BUILDER_MODULE,
    build_hy4_distributed_store,
)
from batchgen.models.hy.hy_v4.weight_map import expected_tensor_names
from batchgen.models.hy.hy_v4.weights import _target_name
from batchgen.models.moonshotai.kimi_linear.distributed_weight_store import (
    read_distributed_metadata,
    read_distributed_weight_config,
)
from batchgen.models.moonshotai.kimi_linear.store_builder import (
    STORE_PAGE_BYTES,
    manifest_segment_spans,
    verify_published_store,
)


def _tiny_hy4_config() -> HyV4Config:
    # 3 layers: layer 0 dense, layers 1..2 MoE with 32 routed experts
    # (divides evenly across 4 nodes x 8 workers = 32 ranks; module_bytes =
    # 3 * (64 * 64 * 2) = 24,576 B = 6 * 4096 B, page-aligned).
    return HyV4Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=8,
        kv_lora_rank=16,
        q_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        qk_head_dim=24,
        compressed_kv_dim=24,
        v_head_dim=16,
        index_n_heads=4,
        index_head_dim=16,
        index_topk=8,
        indexer_types=["full", "shared", "full"],
        n_routed_experts=32,
        num_local_experts=32,
        n_shared_experts=1,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        hc_mult=4,
        swiglu_limit=10.0,
        quantization="bf16",
    )


def _write_synthetic_converted_hy4(tmp_path: Path) -> tuple[Path, Path, HyV4Config]:
    cfg = _tiny_hy4_config()
    cache_dir = tmp_path / "cache"
    converted_dir = cache_dir / "converted_ckpt"
    cache_dir.mkdir(parents=True)
    converted_dir.mkdir(parents=True)

    raw_cfg = {
        "model_type": "hy_v4_vl",
        "architectures": ["HYV4VLForConditionalGeneration"],
        "text_config": {
            "model_type": "hy_v4",
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "moe_intermediate_size": cfg.moe_intermediate_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "kv_lora_rank": cfg.kv_lora_rank,
            "q_lora_rank": cfg.q_lora_rank,
            "qk_nope_head_dim": cfg.qk_nope_head_dim,
            "qk_rope_head_dim": cfg.qk_rope_head_dim,
            "qk_head_dim": cfg.qk_head_dim,
            "v_head_dim": cfg.v_head_dim,
            "index_n_heads": cfg.index_n_heads,
            "index_head_dim": cfg.index_head_dim,
            "index_topk": cfg.index_topk,
            "indexer_types": list(cfg.indexer_types),
            "layer_types": ["deepseek_sparse_attention"] * cfg.num_hidden_layers,
            "mlp_layer_types": ["dense", "sparse", "sparse"],
            "n_routed_experts": cfg.n_routed_experts,
            "n_shared_experts": cfg.n_shared_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "routed_scaling_factor": 2.827,
            "first_k_dense_replace": cfg.first_k_dense_replace,
            "enable_ihc": True,
            "hc_mult": cfg.hc_mult,
            "hc_eps": 1e-6,
            "hc_magnitude": 1.0,
            "gated_mla": True,
            "gating_type": "elementwise",
            "learnable_sink": True,
            "swiglu_limit": cfg.swiglu_limit,
            "enable_lm_head_fp32": True,
            "rope_parameters": {"mrope_section": [2, 1, 1], "rope_theta": 1e7},
            "eos_token_id": 2,
            "bos_token_id": 0,
            "pad_token_id": 1,
        },
    }
    (cache_dir / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")

    skeleton = _build_skeleton(cfg)
    params = dict(skeleton.named_parameters())
    expected = expected_tensor_names(cfg)
    shard_tensors: dict[str, torch.Tensor] = {}
    weight_map: dict[str, str] = {}
    for name in sorted(expected):
        if name.startswith(("vit.", "model.dfly_layers.", "model.visual.")):
            continue
        target = _target_name(name)
        if target not in params:
            continue
        p = params[target]
        dtype = (
            torch.float32
            if (
                ".hc_" in name
                or name.startswith("model.hc_head.")
                or name.endswith(".learnable_sink_param")
                or name.endswith(".mlp.gate.e_score_correction_bias")
            )
            else torch.bfloat16
        )
        t = torch.arange(p.numel(), dtype=torch.float32).reshape(p.shape).to(dtype)
        shard_tensors[name] = t
        weight_map[name] = "model-00001-of-00001.safetensors"

    save_file(shard_tensors, str(cache_dir / "model-00001-of-00001.safetensors"))
    (cache_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}),
        encoding="utf-8",
    )

    pub = build_publication_manifest(cache_dir, cfg)
    for shard in pub.shards:
        buf = bytearray(shard.byte_size)
        for extent in shard.extents:
            raw_t = shard_tensors[extent.source_name].contiguous()
            raw_bytes = raw_t.view(torch.uint8).numpy().tobytes()
            off = extent.tensor.offset
            buf[off : off + len(raw_bytes)] = raw_bytes
        (converted_dir / shard.bin_name).write_bytes(bytes(buf))
        (converted_dir / shard.json_name).write_text(
            json.dumps(shard.metadata(), indent=2), encoding="utf-8"
        )
    return cache_dir, converted_dir, cfg


def test_hy4_launch_capabilities_enable_distributed_weight_store():
    for alias in ("tencent/Hy4", "tencent/hy4", "hy4-a49b"):
        caps = get_model_launch_capabilities(alias)
        assert caps.supports_distributed_weight_store is True
        assert caps.distributed_weight_node_counts == (2, 4)
        assert caps.default_multi_node_distributed_weights is True
        assert "hy.hy_v4.store_builder" in caps.multi_node_default_distributed_message


def test_hy4_store_builder_end_to_end_4_nodes(tmp_path):
    cache_dir, converted_dir, cfg = _write_synthetic_converted_hy4(tmp_path)
    ips = ["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4"]

    for node_rank in (0, 2):
        out_dir = tmp_path / f"store_node{node_rank}"
        cfg_path = build_hy4_distributed_store(
            converted_ckpt=converted_dir,
            cache_dir=cache_dir,
            output_dir=out_dir,
            num_nodes=4,
            node_rank=node_rank,
            node_ips=ips,
            transport="hierarchical_gdr",
            store_residency="resident",
            workers=2,
            publication=False,
        )
        node_cfg = read_distributed_weight_config(cfg_path)
        assert node_cfg["num_moe_layers"] == 2
        assert node_cfg["num_experts"] == 32
        assert node_cfg["num_nodes"] == 4
        assert node_cfg["node_rank"] == node_rank
        assert node_cfg["replicated_bytes"] % STORE_PAGE_BYTES == 0
        assert node_cfg["module_bytes"] == 3 * (64 * 64 * 2)

        verified = verify_published_store(
            cfg_path,
            converted_ckpt=converted_dir,
            cache_dir=cache_dir,
            node_rank=node_rank,
            num_nodes=4,
        )
        manifest = verified["manifest"]
        assert manifest["builder"]["module"] == BUILDER_MODULE
        assert manifest["n_layers"] == 2
        assert manifest["n_experts"] == 32
        assert manifest["experts_per_owner"] == 8

        rows = read_distributed_metadata(
            node_cfg["metadata_path"],
            store_bytes=node_cfg["store_bytes"],
            num_nodes=4,
            n_experts=32,
            module_bytes=node_cfg["module_bytes"],
        )
        routed_rows = [r for r in rows if r.module_key.startswith("routed_expert_")]
        assert len(routed_rows) == 2 * 32 * 3
        # Verify RemoteOffset invariant matches C++ daemon formula bit-for-bit.
        for r in routed_rows:
            if r.tensor_key == "gate_proj.weight":
                _, _, l_str, e_str = r.module_key.split("_")
                layer, expert = int(l_str), int(e_str)
                expected_base = (
                    node_cfg["replicated_bytes"]
                    + ((layer - 1) * 8 + (expert % 8)) * node_cfg["module_bytes"]
                )
                assert r.compact_offset == expected_base
                assert r.owner == expert // 8

        spans = manifest_segment_spans(node_cfg, manifest)
        assert len(spans) == len(manifest["store"]["segments"])


def test_hy4_host_planner_queries_rank_local_expert_not_expert_0():
    cfg = _tiny_hy4_config()
    seen_keys: list[str] = []

    class FakePS:
        def get_weights(self, key: str):
            seen_keys.append(key)
            return {"w": torch.empty(4, 4, dtype=torch.bfloat16)}

    args = types.SimpleNamespace(
        kv_dtype="bf16",
        world_size=32,
        rank=17,  # node 2, local_rank 1 -> owns expert 17
        prefill_attention_tp=8,
        decode_attention_tp=8,
        prefill_moe_mode="resident_ep",
        prefill_moe_ep=None,
        decode_moe_ep=None,
        enable_ep_with_offloading=False,
        ep_offloading_ratio=0.0,
        max_prompt_length=None,
        max_decoding_length=None,
        num_queries=None,
    )
    _HyV4HostPlanner(args, cfg, FakePS())
    assert "routed_expert_1_17" in seen_keys
    assert "routed_expert_1_0" not in seen_keys
