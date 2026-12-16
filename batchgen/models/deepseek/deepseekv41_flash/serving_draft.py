"""Bind the embedded DSpark layers to the target's decode expert arena."""

import torch
from torch import nn
from torch.nn import functional as F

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
        "DraftWeights.bound",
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
    def __init__(self, shape, weight, scale, *, condition=False):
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
        self.condition = condition

    def forward(self, x):
        if self.condition:
            # Prompt suffixes and accepted blocks have arbitrary row counts.
            # Restrict their projections to the same M values used at startup.
            flat = x.reshape(-1, x.size(-1))
            rows = len(flat)
            padded = _condition_rows(rows)
            if padded != rows:
                flat = F.pad(flat, (0, 0, 0, padded - rows))
            out = mxfp8_linear(flat.contiguous(), self.weight, self.scale)
            return out[:rows].view(*x.shape[:-1], -1)
        return mxfp8_linear(x.contiguous(), self.weight, self.scale)


def _condition_rows(n):
    if n <= 1:
        return 1
    if n <= DSparkConfig.block_size + 1:
        return DSparkConfig.block_size + 1
    return max(16, 1 << (n - 1).bit_length())


class DraftWeights:
    """Separate attention and feature fusion from the EP8 expert destinations."""

    def __init__(self, config, weights, device):
        self.cfg = DSparkConfig()
        self.config, self.device = config, device
        self.head = None
        self.bound = False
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

    @staticmethod
    def _unbound():
        raise RuntimeError("DSpark requires resident decode experts")

    def _load_dense(self):
        # Account for the dense storage even when the EP arena is not
        # available yet. Binding the experts preserves the head's identity.
        with torch.device("meta"):
            head = DSparkDraft(self.cfg)
        for block in head.mtp:
            block.hc = serving_hc
            block.ffn = None
        for name, module in list(head.named_modules()):
            if not isinstance(module, nn.Linear):
                continue
            if name.endswith((".wo_a", ".markov_head.head", ".confidence_head.proj")):
                continue
            if name + ".scale" not in self.dense:
                raise ValueError(f"missing DSpark MXFP8 scale for {name}")
            parent, leaf = name.rsplit(".", 1)
            projection = _Projection(
                module.weight.shape, self.dense[name + ".weight"], self.dense[name + ".scale"],
                condition=name.endswith((".main_proj", ".wkv")),
            )
            setattr(head.get_submodule(parent), leaf, projection)
        head.load_state_dict(self.dense, assign=True, strict=True)
        head.parallel_width = self._unbound
        return head.eval().requires_grad_(False)

    def bind(self, store, comm, parallel_width, *, tp_size=1):
        if self.bound:
            raise RuntimeError("DSpark is already bound")
        head = self.get(self.cfg, DSparkDraft)
        for i, block in enumerate(head.mtp):
            module = ServingMoE(self.config, comm, draft=True, tp_size=tp_size)
            block.ffn = DeepSeekV41FlashExpertWrapper(
                module, i, resident=store.bind(module, self.experts[i])
            ).eval()
        head.parallel_width = parallel_width
        self.bound = True

    def get(self, cfg, draft_type):
        if cfg != self.cfg or draft_type is not DSparkDraft:
            raise ValueError("DSpark requires the 1214 decode layout")
        if self.head is None:
            self.head = self._load_dense()
        return self.head

    def prewarm(self, embed, lm_head, *, buckets=(1,)):
        """Trigger draft-only projection shapes and EP kernels before readiness."""
        if not self.bound:
            self._unbound()
        head = self.get(self.cfg, DSparkDraft)
        c = self.cfg
        # The large-M path uses separate activation quantization and GEMM.
        # Cover every condition bucket up to a full sliding window per row.
        limit = _condition_rows(max(buckets) * c.sliding_window)
        for width in (1, c.block_size + 1, *(1 << p for p in range(4, limit.bit_length()))):
            taps = {
                i: torch.zeros(1, width, c.hidden_size, dtype=torch.bfloat16, device=self.device)
                for i in c.target_layer_ids
            }
            kv = head.condition(taps, torch.arange(width, device=self.device)[None])
        parallel_width = head.parallel_width
        try:
            # Each input is already padded to the exact EP launch width.
            head.parallel_width = None
            for rows in buckets:
                ids = torch.zeros(rows, device=self.device, dtype=torch.long)
                rings = kv.new_zeros((rows, len(head.mtp), c.sliding_window, c.head_dim))
                head(ids, ids, rings, embed, lm_head, lambda z: (z.argmax(-1), None))
        finally:
            head.parallel_width = parallel_width
