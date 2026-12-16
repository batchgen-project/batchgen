"""Bind the embedded DSpark layers to the target's decode expert arena."""

import torch
from torch import nn

from batchgen.speculative.algorithms.dspark import DSparkConfig, DSparkDraft

from . import serving_hc
from .serving_moe import ServingMoE
from .serving_mxfp8 import mxfp8_linear
from .wrappers import DeepSeekV41FlashExpertWrapper

MODULE_CONTRACT = {
    "purpose": "Bind DSpark MXFP8 projections, shifted HC and resident 16-expert shards.",
    "state_lifetime": "phase",
    "owned_mutable_state": (
        "DraftWeights.experts",
        "DraftWeights.dense",
        "DraftWeights.head",
    ),
    "allowed_collaborators": (
        "batchgen.speculative.algorithms.dspark",
        "batchgen.models.deepseek.deepseekv41_flash.serving_hc",
        "batchgen.models.deepseek.deepseekv41_flash.serving_moe",
        "batchgen.models.deepseek.deepseekv41_flash.serving_mxfp8",
        "batchgen.models.deepseek.deepseekv41_flash.wrappers",
    ),
}


class _Projection(nn.Module):
    def __init__(self, shape, weight, scale):
        super().__init__()
        if (
            weight.shape != shape or any(n % 32 for n in shape)
            or scale.shape != tuple(n // 32 for n in shape)
            or weight.dtype != torch.float8_e4m3fn
            or scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
            or weight.device != scale.device
            or not weight.is_contiguous() or not scale.is_contiguous()
        ):
            raise ValueError("invalid DSpark MXFP8 weight or scale layout")
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale)

    def forward(self, x):
        return mxfp8_linear(x.contiguous(), self.weight, self.scale)


class DraftWeights:
    """Separate attention and feature fusion from the EP8 expert destinations."""

    def __init__(self, config, weights, device):
        self.cfg = DSparkConfig()
        self.config, self.device = config, device
        self.head = None
        self.experts = [{} for _ in range(config.num_nextn_predict_layers)]
        self.dense = {}
        for key, src in weights.items():
            if not key.startswith("mtp."):
                continue
            _, index, name = key.split(".", 2)
            if name.startswith("ffn."):
                self.experts[int(index)][name[4:]] = src
                continue
            fp32 = any(
                part in key for part in (
                    ".hc_", ".attn_sink", "norm.weight", ".markov_head.head.",
                    ".confidence_head.proj.",
                )
            )
            self.dense[key] = src.to(
                device, torch.float32 if fp32 else src.dtype, non_blocking=True
            )

    def bind(self, store, comm, parallel_width, *, tp_size=1):
        if self.head is not None:
            raise RuntimeError("DSpark is already bound")
        with torch.device("meta"):
            head = DSparkDraft(self.cfg)
        for i, block in enumerate(head.mtp):
            block.hc = serving_hc
            module = ServingMoE(self.config, comm, draft=True, tp_size=tp_size)
            block.ffn = DeepSeekV41FlashExpertWrapper(
                module, i, resident=store.bind(module, self.experts[i])
            )
        for name, module in list(head.named_modules()):
            if not isinstance(module, nn.Linear):
                continue
            if name.endswith((".wo_a", ".markov_head.head", ".confidence_head.proj")):
                continue
            if name + ".scale" not in self.dense:
                raise ValueError(f"missing DSpark MXFP8 scale for {name}")
            parent, leaf = name.rsplit(".", 1)
            projection = _Projection(
                module.weight.shape, self.dense[name + ".weight"], self.dense[name + ".scale"]
            )
            setattr(head.get_submodule(parent), leaf, projection)
        head.load_state_dict(self.dense, assign=True, strict=True)
        head.parallel_width = parallel_width
        self.head = head.eval().requires_grad_(False)

    def get(self, cfg, draft_type):
        if self.head is None or cfg != self.cfg or draft_type is not DSparkDraft:
            raise ValueError("DSpark requires the bound 1214 decode layout")
        return self.head

    def prewarm(self, embed, lm_head):
        """Trigger draft-only projection shapes and EP kernels before readiness."""
        head = self.get(self.cfg, DSparkDraft)
        c = self.cfg
        ids = torch.zeros(1, device=self.device, dtype=torch.long)
        # Triton specializes the M dimension for one row, a multiple of
        # sixteen and the remaining widths, including the K+1 verify span.
        for width in (1, c.block_size + 1, 16):
            taps = {
                i: torch.zeros(1, width, c.hidden_size, dtype=torch.bfloat16, device=self.device)
                for i in c.target_layer_ids
            }
            kv = head.condition(taps, torch.arange(width, device=self.device)[None])
        rings = kv.new_zeros((1, len(head.mtp), c.sliding_window, c.head_dim))
        head(ids, ids, rings, embed, lm_head, lambda z: (z.argmax(-1), None))
