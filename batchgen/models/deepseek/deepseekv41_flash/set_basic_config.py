"""Released V4.1 Flash geometry and engine precision policy."""

import json
from pathlib import Path

import torch

from batchgen.config.config import BasicConfig
from batchgen.config.model_config import BaseModelConfig

from .tensor_contract import BackboneConfig

MODULE_CONTRACT = {
    "purpose": "Validate V4.1 Flash release geometry and select native storage dtypes.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.config.config",
        "batchgen.config.model_config",
        "batchgen.models.deepseek.deepseekv41_flash.tensor_contract",
    ),
}


class DeepSeekV41FlashConfig(BaseModelConfig):
    def __init__(self):
        c = BackboneConfig()
        super().__init__(
            model_type="deepseek_v41",
            architectures=["DeepseekV41ForCausalLM"],
            attention_type="mla",
            topk_method="noaux_tc",
            scoring_func="sqrtsoftplus",
            norm_topk_prob=True,
            use_attention_sink=True,
            num_key_value_heads=1,
            compressed_kv_dim=c.head_dim,
            intermediate_size=c.moe_intermediate_size,
            num_local_experts=c.n_routed_experts,
            sliding_window_size=c.sliding_window,
            rope_scaling=dict(
                rope_type="yarn",
                factor=c.rope_factor,
                beta_fast=c.beta_fast,
                beta_slow=c.beta_slow,
                original_max_position_embeddings=c.original_seq_len,
            ),
            quantization="fp8",
            quantization_config=dict(
                quant_method="fp8",
                activation_scheme="dynamic",
                weight_block_size=[32, 32],
                scale_fmt="ue8m0",
                expert_dtype="fp4",
            ),
            bos_token_id=0,
            eos_token_id=1,
            pad_token_id=2,
        )
        vars(self).update(vars(c))
        self.image_token_id = 129264

    @classmethod
    def from_dir(cls, model_dir):
        raw = json.loads((Path(model_dir) / "config.json").read_text())
        config = cls()
        for key, expected in (
            ("model_type", config.model_type),
            ("dtype", "bfloat16"),
            ("quantization_config", config.quantization_config),
        ):
            if raw.get(key) != expected:
                raise ValueError(
                    f"deepseek_v41 unsupported {key}={raw.get(key)!r}"
                )
        text = raw["text_config"]
        for name in (
            "num_key_value_heads",
            "topk_method",
            "scoring_func",
            "norm_topk_prob",
        ):
            if text.get(name) != getattr(config, name):
                raise ValueError(
                    f"deepseek_v41 unsupported {name}={text.get(name)!r}"
                )
        actual = BackboneConfig.from_config(raw)
        for name, value in vars(actual).items():
            if value != getattr(config, name):
                raise ValueError(f"deepseek_v41 unsupported {name}={value!r}")
        return config


class DeepSeekV41FlashBasicConfig(BasicConfig):
    def __init__(self, gpu_arch, **overrides):
        if gpu_arch not in ("hopper", "blackwell"):
            raise ValueError(f"deepseek_v41 unsupported gpu_arch={gpu_arch!r}")
        super().__init__(gpu_arch=gpu_arch)
        for name, dtype, aliases in (
            ("weight_dtype", "float8_e4m3fn", ("fp8", "float8")),
            ("kv_dtype", "float8_e4m3fn", ("fp8", "float8")),
            ("attention_dtype", "bfloat16", ("bf16",)),
            ("activation_dtype", "bfloat16", ("bf16",)),
            ("expert_dtype", "float4_e2m1fn_x2", ("fp4",)),
            ("scale_dtype", "float8_e8m0fnu", ("ue8m0",)),
        ):
            requested = overrides.pop(name, None)
            if requested is not None and str(requested).lower() not in (
                dtype,
                *aliases,
            ):
                raise ValueError(
                    f"deepseek_v41 unsupported {name}={requested!r}"
                )
            setattr(self, name, dtype)
            setattr(self, name + "_torch", getattr(torch, dtype))
        if overrides:
            raise ValueError(
                f"Unknown basic config fields: {sorted(overrides)}"
            )
        self.prefill_moe_mode = "streamed"
        self.enable_cuda_graphs = True
        self.module_types = []  # Model wrappers own the transfer buffers.


def checkpoint_shapes():
    """Normalized on-disk shapes, including packed pairs and block scales."""
    c = BackboneConfig()
    h, d, q = c.hidden_size, c.head_dim, c.q_lora_rank
    heads = c.num_attention_heads
    out = c.o_groups * c.o_lora_rank
    inter, hc = c.moe_intermediate_size, c.hc_mult
    shapes = {
        "embed.weight": (c.vocab_size, h),
        "head.weight": (c.vocab_size, h),
        "norm.weight": (h,),
        "image_start": (h,),
        "image_end": (h,),
        "image_newline": (h,),
    }

    def linear(name, rows, cols, *, routed=False):
        shapes[name + ".weight"] = (rows, cols // 2 if routed else cols)
        shapes[name + ".scale"] = (rows if routed else rows // 32, cols // 32)

    v = c.vision_config
    width = v.vision_dim
    shapes["vision.patch_embed.proj.weight"] = (
        width,
        3 * v.vision_patch_size**2,
    )
    shapes["vision.patch_embed.proj.bias"] = shapes["vision.norm.weight"] = (
        width,
    )
    for i in range(v.vision_n_layers):
        p = f"vision.blocks.{i}."
        shapes[p + "norm1.weight"] = shapes[p + "norm2.weight"] = (width,)
        shapes[p + "attn.wqkv.weight"] = (3 * width, width)
        shapes[p + "attn.wqkv.bias"] = (3 * width,)
        shapes[p + "attn.wo.weight"] = (width, width)
        shapes[p + "attn.wo.bias"] = (width,)
        shapes[p + "mlp.w1.weight"] = (2 * v.vision_inter_dim, width)
        shapes[p + "mlp.w2.weight"] = (width, v.vision_inter_dim)
    shapes["aligner.w1.weight"] = (h, width * v.vision_downsample_ratio**2)
    shapes["aligner.w2.weight"] = (h, h)
    shapes["aligner.w1.bias"] = shapes["aligner.w2.bias"] = (h,)
    for i, rows in zip(
        c.engram_layer_ids, c.engram_num_embeddings, strict=True
    ):
        p = f"layers.{i}.engram."
        shapes[p + "embed.weight"] = (rows, c.engram_head_dim)
        shapes[p + "embed.scale"] = (rows, c.engram_head_dim // 32)
        shapes[p + "q_weight"] = shapes[p + "k_weight"] = (hc, h)
        linear(
            p + "wkv",
            (hc + 1) * h,
            (c.engram_max_ngram_size - 1)
            * c.engram_n_heads
            * c.engram_head_dim,
        )

    def block(p, experts):
        for stream in ("attn", "ffn"):
            shapes[p + stream + "_norm.weight"] = (h,)
            mix = (2 + hc) * hc
            shapes[p + "hc_" + stream + "_fn"] = (mix, hc * h)
            shapes[p + "hc_" + stream + "_base"] = (mix,)
            shapes[p + "hc_" + stream + "_scale"] = (3,)
        a = p + "attn."
        shapes[a + "attn_sink"] = (heads,)
        shapes[a + "q_norm.weight"] = (q,)
        shapes[a + "kv_norm.weight"] = (d,)
        linear(a + "wq_a", q, h)
        linear(a + "wq_b", heads * d, q)
        linear(a + "wkv", d, h)
        linear(a + "wo_a", out, heads * d // c.o_groups)
        linear(a + "wo_b", h, out)
        f = p + "ffn."
        shapes[f + "gate.weight"] = (experts, h)
        shapes[f + "gate.bias"] = shapes[f + "gate.bias_vl"] = (experts,)
        for w, rows, cols in (
            ("w1", inter, h),
            ("w2", h, inter),
            ("w3", inter, h),
        ):
            linear(f + "shared_experts." + w, rows, cols)
            for e in range(experts):
                linear(f + f"experts.{e}." + w, rows, cols, routed=True)

    for i in range(c.num_hidden_layers):
        block(f"layers.{i}.", c.n_routed_experts)
        a = f"layers.{i}.attn."
        if i in c.kv_source_layer_ids:
            shapes[a + "compressor.norm.weight"] = (d,)
            shapes[a + "compressor.wkv.weight"] = (d, h)
            if c.compress_ratios[i] > 1:
                shapes[a + "compressor.wgate.weight"] = (d, h)
            shapes[a + "indexer.wk.weight"] = (c.index_head_dim, d)
            shapes[a + "indexer.k_norm.weight"] = (c.index_head_dim,)
        if i in c.index_source_layer_ids:
            shapes[a + "indexer.weights_proj.weight"] = (c.index_n_heads, h)
            linear(a + "indexer.wq_b", c.index_n_heads * c.index_head_dim, q)
    for i in range(c.num_nextn_predict_layers):
        block(f"mtp.{i}.", c.dspark_n_routed_experts)
    linear("mtp.0.main_proj", h, h * len(c.dspark_target_layer_ids))
    shapes["mtp.0.main_norm.weight"] = (h,)
    last = f"mtp.{c.num_nextn_predict_layers - 1}."
    shapes[last + "norm.weight"] = (h,)
    for part in ("embed", "head"):
        shapes[last + f"markov_head.{part}.weight"] = (
            c.vocab_size,
            c.dspark_markov_rank,
        )
    shapes[last + "confidence_head.proj.weight"] = (1, h + c.dspark_markov_rank)
    return shapes
