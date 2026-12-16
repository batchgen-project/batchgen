"""DSpark drafting. Only verified target features enter persistent KV.

Numerical contract shared with V4.1 CSA2 and the shifted HC backbone:
rotate the last adjacent channel pairs before rounding KV, undo the
rotation before grouped WO-A, and accumulate the sink in FP32. The gate
selects with correction bias but normalizes the original scores. Weight
the clamped SwiGLU activation before BF16 and the down-projection quantizer.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from batchgen.contracts.spec_algorithm import (
    CaptureSpec,
    SpecCapability,
    SpecDraftPlan,
)
from batchgen.speculative.algorithms.common import (
    AlgorithmBase,
    Rotary,
    preserve_module_shapes,
    project_target_logits,
)
from batchgen.speculative.algorithms.draft_kv import MLADraftKVCacheStore
from batchgen_kernels.ue8m0 import BlockLinear, decode_ue8m0, round_fp8_groups

MODULE_CONTRACT = {
    "purpose": "Draft DSpark blocks and commit verified target KV prefixes.",
    "state_lifetime": "round",
    "owned_mutable_state": (
        "DSparkAlgorithm.cache",
        "DSparkRing.rows",
        "DSparkRing.staged",
    ),
    "allowed_collaborators": (
        "batchgen.contracts.spec_algorithm",
        "batchgen.speculative.algorithms.common",
        "batchgen.speculative.algorithms.draft_kv",
        "batchgen_kernels.ue8m0",
    ),
}


@dataclass(frozen=True)
class DSparkConfig:
    hidden_size: int = 5120
    vocab_size: int = 129280
    num_attention_heads: int = 64
    head_dim: int = 512
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    qk_rope_head_dim: int = 64
    rope_theta: float = 10000.0
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    rms_norm_eps: float = 1e-20
    markov_rank: int = 256
    n_routed_experts: int = 128
    num_experts_per_tok: int = 3
    moe_intermediate_size: int = 2304
    swiglu_limit: float = 10.0
    routed_scaling_factor: float = 1.5
    noise_token_id: int = 128799
    target_layer_ids: tuple = (37, 38, 39)
    block_size: int = 5
    num_nextn_predict_layers: int = 3
    sliding_window: int = 128

    @property
    def hidden_state_layers(self):
        return self.target_layer_ids

    @property
    def capture_spec(self):
        return CaptureSpec(
            self.target_layer_ids, "pre_layer_hc_mean", self.hidden_size,
            "deepseek-v41-dspark",
        )

    @property
    def softmax_scale(self):
        return self.head_dim**-0.5

    def make_rotary(self, dim):
        # Official inference/model.py:681-688 disables YaRN for pure sliding
        # windows. DSparkAttention always has compress_ratio == 0.
        return Rotary(
            dim,
            theta=self.rope_theta,
            factor=1.0,
            interleaved=True,
            rope_type="default",
            mscale=0.0,
            mscale_all_dim=0.0,
        )

    def __post_init__(self):
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 1:
            raise ValueError("invalid DSpark RoPE theta")
        if (
            self.block_size,
            self.num_nextn_predict_layers,
            self.sliding_window,
        ) != (5, 3, 128) or len(self.target_layer_ids) != 3:
            raise ValueError(
                "DSpark requires three stages, three taps, five slots and window 128"
            )
        if (
            not 0 <= self.noise_token_id < self.vocab_size
            or not 0 < self.num_experts_per_tok <= self.n_routed_experts
            or self.o_groups < 1
            or self.num_attention_heads < 1
            or self.num_attention_heads % self.o_groups
            or not 0 < self.qk_rope_head_dim <= self.head_dim
            or self.qk_rope_head_dim % 2
            or self.hc_sinkhorn_iters < 1
        ):
            raise ValueError("invalid DSpark geometry")


class DSparkRing:
    """One [layers, window, dim] latent ring per sequence. Staging never aliases rows."""

    def __init__(self, cfg, dtype):
        self.shape = (
            cfg.num_nextn_predict_layers,
            cfg.sliding_window,
            cfg.head_dim,
        )
        self.dtype = dtype
        self.bytes_per_sequence = (
            torch.Size(self.shape).numel() * dtype.itemsize
        )
        self.rows = {}
        self.staged = None

    def allocate(self, ids, *geometry):
        for sid in ids:
            self.rows[sid] = torch.zeros(self.shape, dtype=self.dtype)

    def stage(self, ids, starts, values):
        if self.staged is not None:
            raise RuntimeError("unresolved KV transaction")
        if (
            len(set(ids)) != len(ids)
            or any(sid not in self.rows for sid in ids)
            or starts.dtype not in (torch.int32, torch.int64)
            or (starts < 0).any()
            or values.ndim != 4
            or values.shape
            != (len(ids), self.shape[0], values.size(2), self.shape[2])
            or values.dtype != self.dtype
            or starts.shape != (len(ids),)
        ):
            raise ValueError("invalid staged KV")
        self.staged = (ids, starts, values)

    def commit_accepted(self, n_accepted):
        if self.staged is None:
            raise RuntimeError("missing staged KV")
        ids, starts, values = self.staged
        counts = torch.as_tensor(n_accepted).expand(len(ids))
        if (
            counts.dtype not in (torch.int32, torch.int64)
            or not ((counts >= 0) & (counts <= values.size(2))).all()
        ):
            raise ValueError("invalid accepted prefix")
        for sid, start, row, n in zip(ids, starts, values, counts):
            # For long prefill chunks each physical slot gets exactly its last write.
            lanes = torch.arange(max(0, int(n) - self.shape[1]), int(n))
            self.rows[sid][:, (start + lanes) % self.shape[1]] = row[:, lanes]
        self.staged = None

    def rollback(self):
        self.staged = None

    def evict(self, ids):
        for sid in ids:
            self.rows.pop(sid, None)

    def stats(self):
        return {
            "active_sequences": len(self.rows),
            "bytes_per_sequence": self.bytes_per_sequence,
        }


class _DraftProjection(BlockLinear):
    """Accumulate independently scaled 32-channel dots in checkpoint K order."""

    def forward(self, x):
        if x.device.type != "cpu":
            raise ValueError("CPU DSpark projections require CPU inputs")
        a = round_fp8_groups(x).float()
        scales = decode_ue8m0(self.scale)
        if self.packed:
            raw = self.weight.view(torch.uint8)
            code = torch.stack((raw & 15, raw >> 4), -1).flatten(-2).long()
            levels = x.new_tensor(
                [0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32
            )
            w = torch.cat((levels, -levels))[code]
        else:
            w = self.weight.float()
            scales = scales.repeat_interleave(32, 0)[: w.size(0)]
        out = a.new_zeros((*x.shape[:-1], len(w)))
        for act, weight, scale in zip(
            a.split(32, -1), w.split(32, -1), scales.T, strict=True
        ):
            out.add_(F.linear(act, weight) * scale)
        return out.to(x.dtype)


class Norm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        h = x.float()
        return (
            h
            * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.eps)
            * self.weight.float()
        ).to(x.dtype)


def rotary(x, positions, dim, inverse=False, *, rope=None):
    """Apply plain sliding-window RoPE to the last adjacent pairs of each head."""
    if rope is None:
        rope = DSparkConfig().make_rotary(dim)
    angle = positions.float()[..., None] * rope._inv_freq(x.device)
    phase = torch.polar(torch.ones_like(angle), angle)
    if x.ndim == 4:
        phase = phase.unsqueeze(-2)
    z = torch.view_as_complex(x[..., -dim:].float().unflatten(-1, (-1, 2)))
    rotated = torch.view_as_real(
        z * (phase.conj() if inverse else phase)
    ).flatten(-2)
    return torch.cat((x[..., :-dim], rotated.to(x.dtype)), -1)


def attend(q, kv, sink, lengths, softmax_scale=None):
    """Online softmax with 64-key tiles and a zero-valued learned sink."""
    if softmax_scale is None:
        softmax_scale = q.size(-1) ** -0.5
    # Pack the draft immediately after the live prefix, as in sparse top-k.
    # Gaps would change BF16 rounding at the 64-key softmax tile boundary.
    window = kv.size(1) - q.size(1)
    live = lengths.clamp_max(window)[:, None]
    slots = torch.arange(kv.size(1), device=q.device)
    visible = slots < live + q.size(1)
    indices = torch.where(slots < live, slots, window + slots - live)
    kv = kv.gather(
        1,
        indices.masked_fill(~visible, 0)
        .unsqueeze(-1)
        .expand(-1, -1, kv.size(-1)),
    )
    query = q.float()
    maximum = query.new_full((*q.shape[:-1], 1), -1e30)
    total = torch.zeros_like(maximum)
    output = torch.zeros_like(query)
    for live_tile, values in zip(visible.split(64, -1), kv.split(64, 1), strict=True):
        values = values[:, None].float()
        tile = query @ values.transpose(-1, -2) * softmax_scale
        tile.masked_fill_(~live_tile[:, None, None], -torch.inf)
        new = torch.maximum(maximum, tile.amax(-1, keepdim=True))
        factor = (maximum - new).exp()
        probs = (tile - new).exp()
        total = total * factor + probs.sum(-1, keepdim=True)
        output = output * factor + probs.to(q.dtype).float() @ values
        maximum = new
    return (output / (total + (sink[None, None, :, None] - maximum).exp())).to(
        q.dtype
    )


class DSparkAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cfg = c
        h, d = c.num_attention_heads, c.head_dim
        self.rope = c.make_rotary(c.qk_rope_head_dim)
        self.softmax_scale = c.softmax_scale
        self.attn_sink = nn.Parameter(torch.zeros(h))
        self.wq_a = nn.Linear(c.hidden_size, c.q_lora_rank, False)
        self.q_norm = Norm(c.q_lora_rank, c.rms_norm_eps)
        self.wq_b = nn.Linear(c.q_lora_rank, h * d, False)
        self.wkv = nn.Linear(c.hidden_size, d, False)
        self.kv_norm = Norm(d, c.rms_norm_eps)
        self.wo_a = nn.Linear(
            h * d // c.o_groups, c.o_groups * c.o_lora_rank, False
        )
        self.wo_b = nn.Linear(c.o_groups * c.o_lora_rank, c.hidden_size, False)

    def project_kv(self, x, positions):
        return round_fp8_groups(
            rotary(
                self.kv_norm(self.wkv(x)),
                positions,
                self.cfg.qk_rope_head_dim,
                rope=self.rope,
            )
        )

    def forward(self, x, positions, ring):
        c = self.cfg
        q = self.wq_b(self.q_norm(self.wq_a(x))).unflatten(
            -1, (c.num_attention_heads, c.head_dim)
        )
        q = rotary(q, positions, c.qk_rope_head_dim, rope=self.rope)
        kv = torch.cat((ring, self.project_kv(x, positions)), 1)
        out = attend(q, kv, self.attn_sink, positions[:, 0], self.softmax_scale)
        out = rotary(
            out, positions, c.qk_rope_head_dim, True, rope=self.rope
        )
        out = out.reshape(*x.shape[:2], c.o_groups, -1)
        weight = self.wo_a.weight.view(c.o_groups, c.o_lora_rank, -1)
        grouped = torch.einsum("bsgd,grd->bsgr", round_fp8_groups(out), weight)
        return self.wo_b(grouped.flatten(2))


class Expert(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, m = c.hidden_size, c.moe_intermediate_size
        self.w1 = nn.Linear(d, m, False)
        self.w2 = nn.Linear(m, d, False)
        self.w3 = nn.Linear(d, m, False)
        self.limit = c.swiglu_limit

    def forward(self, x, weight=1.0):
        gate = self.w1(x).float().clamp_max(self.limit)
        up = self.w3(x).float().clamp(-self.limit, self.limit)
        return self.w2((F.silu(gate) * up * weight).to(x.dtype))


class MoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.topk = c.num_experts_per_tok
        self.route_scale = c.routed_scaling_factor
        self.gate = nn.Linear(c.hidden_size, c.n_routed_experts)
        self.experts = nn.ModuleList(
            Expert(c) for _ in range(c.n_routed_experts)
        )
        self.shared_experts = Expert(c)

    def forward(self, hidden):
        x = hidden.flatten(0, 1)
        scores = F.softplus(
            F.linear(x.float(), self.gate.weight.float())
        ).sqrt()
        idx = (scores + self.gate.bias.float()).topk(self.topk, -1).indices
        weights = scores.gather(1, idx)
        if self.topk > 1:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        weights = weights * self.route_scale
        result = torch.zeros_like(x, dtype=torch.float32)
        for i, expert in enumerate(self.experts):
            row, col = torch.where(idx == i)
            if row.numel():
                result[row] += expert(x[row], weights[row, col, None])
        return (result + self.shared_experts(x)).to(x.dtype).view_as(hidden)


def collapse(x, pre):
    return (pre.unsqueeze(-1) * x.float()).sum(2).to(x.dtype)


class DSparkBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cfg = c
        self.hc = None
        self.attn = DSparkAttention(c)
        self.ffn = MoE(c)
        h = c.hc_mult
        size = h * (2 + h)
        for name in ("attn", "ffn"):
            setattr(self, name + "_norm", Norm(c.hidden_size, c.rms_norm_eps))
            setattr(
                self,
                "hc_" + name + "_fn",
                nn.Parameter(torch.empty(size, h * c.hidden_size)),
            )
            setattr(
                self, "hc_" + name + "_base", nn.Parameter(torch.empty(size))
            )
            setattr(self, "hc_" + name + "_scale", nn.Parameter(torch.empty(3)))

    def mixes(self, x, name):
        c = self.cfg
        h, eps = c.hc_mult, c.hc_eps
        fn, base, scale = (
            getattr(self, "hc_" + name + "_" + suffix).float()
            for suffix in ("fn", "base", "scale")
        )
        if self.hc is not None:
            return self.hc.hc_mixes(x, fn, scale, base)
        flat = x.flatten(2).float()
        mix = F.linear(flat, fn) * torch.rsqrt(
            flat.square().mean(-1, keepdim=True) + c.rms_norm_eps
        )
        factors = torch.cat(
            (scale[0].expand(h), scale[1].expand(h), scale[2].expand(h * h))
        )
        pre, post, comb = (mix * factors + base).split([h, h, h * h], -1)
        comb = comb.unflatten(-1, (h, h)).softmax(-1) + eps
        for i in range(c.hc_sinkhorn_iters):
            if i:
                comb = comb / (comb.sum(-1, keepdim=True) + eps)
            comb = comb / (comb.sum(-2, keepdim=True) + eps)
        return pre.sigmoid() + eps, 2 * post.sigmoid(), comb

    def forward(self, x, pre, positions, ring):
        for name in ("attn", "ffn"):
            next_pre, post, comb = self.mixes(x, name)
            reduce = self.hc.hc_pre if self.hc is not None else collapse
            hidden = getattr(self, name + "_norm")(reduce(x, pre))
            y = (
                self.attn(hidden, positions, ring)
                if name == "attn"
                else self.ffn(hidden)
            )
            if self.hc is not None:
                x = self.hc.hc_post(y, x, post, comb)
            else:
                residual = (comb.unsqueeze(-1) * x.unsqueeze(-2)).sum(2)
                x = (post.unsqueeze(-1) * y.unsqueeze(2) + residual).to(x.dtype)
            pre = next_pre
        return x, pre


class MarkovHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed = nn.Embedding(c.vocab_size, c.markov_rank)
        self.head = nn.Linear(c.markov_rank, c.vocab_size, False)

    def forward(self, ids):
        embed = self.embed(ids)
        return F.linear(embed.float(), self.head.weight.float()), embed


class ConfidenceHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.proj = nn.Linear(c.hidden_size + c.markov_rank, 1, False)

    def forward(self, hidden, embed):
        return F.linear(
            torch.cat((hidden, embed), -1).float(), self.proj.weight.float()
        ).squeeze(-1)


class DSparkDraft(nn.Module):
    @preserve_module_shapes()
    def __init__(self, c):
        super().__init__()
        self.cfg = c
        self.parallel_width = None
        self.mtp = nn.ModuleList(
            DSparkBlock(c) for _ in range(c.num_nextn_predict_layers)
        )
        first, last = self.mtp[0], self.mtp[-1]
        first.main_proj = nn.Linear(
            c.hidden_size * len(c.target_layer_ids), c.hidden_size, False
        )
        first.main_norm = Norm(c.hidden_size, c.rms_norm_eps)
        last.norm = Norm(c.hidden_size, c.rms_norm_eps)
        last.markov_head = MarkovHead(c)
        last.confidence_head = ConfidenceHead(c)

    @classmethod
    def from_checkpoint(cls, c, state, dtype):
        """Bind mtp.* tensors without first materializing a full dense draft."""
        with torch.device("meta"):
            model = cls(c)
        tensors = {}
        for key, value in state.items():
            name = (
                key.removeprefix("model.")
                .replace(".self_attn.", ".attn.")
                .replace(".mlp.", ".ffn.")
                .replace(".weight_scale_inv", ".scale")
                .replace(".e_score_correction_bias", ".bias")
            )
            if name in tensors or value.device.type != "cpu":
                raise ValueError(f"duplicate or non-CPU tensor {name}")
            tensors[name] = value
        for name, module in list(model.named_modules()):
            if isinstance(module, MoE):
                # Image-specific router bias is unused for text drafts.
                tensors.pop(name + ".gate.bias_vl", None)
            if not isinstance(module, nn.Linear):
                continue
            key = name + ".weight"
            weight = tensors[key]
            scale = tensors.get(name + ".scale")
            if scale is None:
                if weight.dtype not in (torch.bfloat16, torch.float32):
                    raise ValueError(f"missing scales for {key}")
                continue
            linear = _DraftProjection(weight, scale)
            if linear.packed != (".experts." in name) or weight.shape != (
                module.out_features,
                module.in_features // (2 if linear.packed else 1),
            ):
                raise ValueError(f"incorrect quantized projection {name}")
            if name.endswith(".wo_a"):
                # The checkpoint converter materializes BF16 grouped output weights.
                tensors[key] = (
                    weight.float()
                    * decode_ue8m0(tensors.pop(name + ".scale"))
                    .repeat_interleave(32, 0)
                    .repeat_interleave(32, 1)[: weight.size(0)]
                ).to(dtype)
            elif name.endswith(
                (".gate", ".markov_head.head", ".confidence_head.proj")
            ):
                raise ValueError(f"expected dense weights for {name}")
            else:
                parent, attr = name.rsplit(".", 1)
                setattr(model.get_submodule(parent), attr, linear)
        for name, _ in model.named_parameters():
            value = tensors[name]
            if value.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f"unexpected dtype for {name}")
            fp32 = any(
                part in name
                for part in (
                    ".hc_",
                    ".attn_sink",
                    ".gate.",
                    "norm.weight",
                    ".markov_head.head.",
                    ".confidence_head.proj.",
                )
            )
            tensors[name] = value.to(torch.float32 if fp32 else dtype)
        model.load_state_dict(tensors, strict=True, assign=True)
        return model.eval().requires_grad_(False)

    def condition(self, taps, positions):
        hidden = torch.cat([taps[i] for i in self.cfg.target_layer_ids], -1)
        first = self.mtp[0]
        main = first.main_norm(first.main_proj(hidden))
        return torch.stack(
            [layer.attn.project_kv(main, positions) for layer in self.mtp], 1
        )

    def forward(self, tokens, starts, rings, embed, lm_head, sample):
        c = self.cfg
        local_rows = len(tokens)
        if self.parallel_width is not None:
            # Empty and short ranks must execute the same three EP8 rounds.
            pad = self.parallel_width() - local_rows
            if pad < 0:
                raise ValueError("draft exceeds the synchronized EP8 width")
            tokens = F.pad(tokens, (0, pad))
            starts = F.pad(starts, (0, pad))
            rings = F.pad(rings, (0, 0, 0, 0, 0, 0, 0, pad))
        ids = tokens.new_full((len(tokens), c.block_size), c.noise_token_id)
        ids[:, 0] = tokens
        positions = starts[:, None] + torch.arange(
            c.block_size, device=starts.device
        )
        x = embed(ids).unsqueeze(2).expand(-1, -1, c.hc_mult, -1).contiguous()
        pre = x.new_zeros(x.shape[:-1], dtype=torch.float32)
        pre[:, :, 0] = 1.0
        for i, layer in enumerate(self.mtp):
            x, pre = layer(x, pre, positions, rings[:, i])
        last = self.mtp[-1]
        reduce = last.hc.hc_pre if last.hc is not None else collapse
        hidden = reduce(x, pre)[:local_rows]
        tokens = tokens[:local_rows]
        logits = project_target_logits(
            last.norm(hidden), lm_head, c.vocab_size
        ).float()
        outputs, embeds, probs = [tokens], [], []
        for i in range(c.block_size):
            bias, feature = last.markov_head(outputs[-1])
            logits[:, i] += bias
            next_id, p = sample(logits[:, i : i + 1])
            outputs.append(next_id[:, 0])
            embeds.append(feature)
            if p is not None:
                probs.append(p)
        confidence = last.confidence_head(hidden, torch.stack(embeds, 1))
        return (
            torch.stack(outputs, 1),
            logits,
            confidence,
            torch.cat(probs, 1) if probs else None,
        )


class _DSparkCapability(SpecCapability):
    # Retention is derived from the checkpoint contract. Preserve value
    # comparisons with the public, frozen SpecCapability record.
    def __eq__(self, other):
        if not isinstance(other, SpecCapability):
            return NotImplemented
        return vars(self) == vars(other)

    __hash__ = SpecCapability.__hash__

    @property
    def retains_selection_history(self):
        # Sliding MLA consumes only target hidden states, never DSA selections.
        return False


class DSparkAlgorithm(AlgorithmBase):
    name = "dspark"
    config_type = DSparkConfig

    @property
    def capability(self):
        return self.capture_capability(self.cfg)

    @staticmethod
    def capture_capability(cfg):
        c = cfg if cfg is not None else DSparkConfig()
        return _DSparkCapability(
            max_draft_k=c.block_size,
            requires_hidden_states=True,
            hidden_state_layers=c.target_layer_ids,
            uses_target_embedded_weights=True,
            requires_target_embed_ref=True,
            requires_target_lm_head_ref=True,
            has_draft_kv=True,
            draft_kv_layers=c.num_nextn_predict_layers,
            capture_spec=c.capture_spec,
            prefill_history_mode="hidden_history",
        )

    @property
    def cache_geometry(self):
        if isinstance(self.cache, MLADraftKVCacheStore):
            d = self.cfg.qk_rope_head_dim
            return self.cfg.head_dim - d, d
        return 1, self.cfg.head_dim

    def load(self, engine, draft_path=None, cfg=None):
        if draft_path is not None:
            raise ValueError("DSpark uses embedded mtp weights")
        if self.cfg is None and (
            not cfg or isinstance(cfg, dict) and set(cfg) == {"state_dict"}
        ):
            self.cfg = DSparkConfig()
        state = self._configure(engine, cfg)
        factory = getattr(engine, "mtp_head", None)
        if self.device.type == "cuda" or (
            self.device.type == "cpu" and callable(factory) and state is None
            and getattr(engine, "mtp_state_dict", None) is None
        ):
            if state is not None or not callable(factory) or self.dtype != torch.bfloat16:
                raise ValueError("DSpark requires a bound BF16 target mtp_head")
            self.head = factory(self.cfg, DSparkDraft)
            self.cache = MLADraftKVCacheStore(self.cfg.sliding_window, rollback_tokens=1)
        elif self.device.type == "cpu":
            if state is None:
                state = getattr(engine, "mtp_state_dict", None)
            if not state:
                raise ValueError("DSpark requires mtp_state_dict")
            self.head = DSparkDraft.from_checkpoint(self.cfg, state, self.dtype)
            self.cache = DSparkRing(self.cfg, self.dtype)
        else:
            raise ValueError("DSpark requires a CUDA target or CPU reference")
        self._loaded = True

    def _append(self, ids, starts, values, counts):
        if isinstance(self.cache, MLADraftKVCacheStore):
            for layer, kv in enumerate(values.unbind(1)):
                latent, rope = kv.split(self.cache_geometry, dim=-1)
                self.cache.append(ids, layer, latent, rope, counts=counts.long())
        else:
            self.cache.stage(ids, starts, values)
            self.cache.commit_accepted(counts)

    def _rings(self, ids, starts):
        if not isinstance(self.cache, MLADraftKVCacheStore):
            return torch.stack([self.cache.rows[sid] for sid in ids])
        c = self.cfg
        if not ids:
            return torch.empty(
                0, c.num_nextn_predict_layers, c.sliding_window, c.head_dim,
                dtype=self.dtype, device=self.device,
            )
        # Prefill retained only a suffix. Convert cache-relative positions
        # back to the absolute ring order used by the tiled draft softmax.
        slots = torch.arange(c.sliding_window, device=self.device)
        age = (starts[:, None] - 1 - slots) % c.sliding_window
        rings = []
        for i in range(c.num_nextn_predict_layers):
            saved = self.cache.slice_rows(ids, i)
            torch._assert_async(
                (saved.lengths >= starts.clamp_max(c.sliding_window)).all(),
                "DSpark is missing part of the committed attention window",
            )
            source = (saved.lengths[:, None] - 1 - age) % self.cache.max_tokens
            kv = torch.cat((saved.latent, saved.rope_key), -1)
            rings.append(kv.gather(1, source[..., None].expand(-1, -1, c.head_dim)))
        return torch.stack(rings, 1)

    @torch.no_grad()
    def on_prefill(self, view, hidden_taps, first_tokens):
        taps, counts = self._prime(view, hidden_taps)
        ids = view.state.batch_key
        if not ids:
            return
        source = getattr(view, "host_hidden_taps", taps)
        width = getattr(
            view, "history_width", next(iter(taps.values())).size(1)
        )
        # Gather only the live suffix, retaining absolute RoPE positions.
        starts = (counts - self.cfg.sliding_window).clamp_min(0)
        positions = starts[:, None] + torch.arange(
            min(width, self.cfg.sliding_window), device=self.device
        )
        indices = torch.minimum(positions, counts[:, None] - 1)
        if hasattr(view, "host_hidden_taps"):
            # Slice on the owner of the history so only the last window
            # crosses PCIe, even on a million-token resume.
            lengths = torch.as_tensor(view.host_lengths, dtype=torch.long, device="cpu")
            if lengths.shape != counts.shape or not (lengths > 0).all():
                raise ValueError("invalid DSpark host history lengths")
            torch._assert_async(
                (lengths.to(self.device, non_blocking=True) == counts).all(),
                "host and device history lengths disagree",
            )
            offsets = (lengths - self.cfg.sliding_window).clamp_min(0)
            indices = torch.minimum(
                offsets[:, None] + torch.arange(positions.size(1), device="cpu"),
                lengths[:, None] - 1,
            )
        history = {}
        for layer in self.cfg.target_layer_ids:
            values = source[layer]
            if values.device != indices.device or values.dtype != self.dtype:
                raise ValueError("invalid DSpark history storage")
            torch._assert_async((indices < values.size(1)).all(), "missing target history")
            history[layer] = values.gather(
                1, indices.unsqueeze(-1).expand(-1, -1, self.cfg.hidden_size)
            ).to(self.device, non_blocking=True)
        self._append(ids, starts, self.head.condition(history, positions), counts - starts)

    @torch.no_grad()
    def propose(self, view, hidden_taps, last_tokens):
        ids = self._begin(view)
        if not view.draft_k or (not ids and self.head.parallel_width is None):
            return self._empty(len(ids), view.draft_k)
        rings = self._rings(ids, view.state.cache_seqlens)
        tokens, _, _, probs = self.head(
            last_tokens,
            view.state.cache_seqlens,
            rings,
            self.target_embed_tokens,
            self.target_lm_head,
            self._sample,
        )
        k = view.draft_k
        return SpecDraftPlan(
            k, tokens[:, 1 : k + 1], None if probs is None else probs[:, :k]
        )

    @torch.no_grad()
    def on_commit(self, view, acc, verify):
        ids = self._end(view)
        if not ids:
            return
        taps = self._taps(verify.hidden_taps, len(ids))
        width = view.draft_k + 1
        if next(iter(taps.values())).size(1) != width:
            raise ValueError("expected K+1 target taps")
        starts = view.state.cache_seqlens
        lanes = torch.arange(width, device=self.device)
        # Inactive verification positions may contain arbitrary padding, including NaNs.
        active = lanes < acc.counts[:, None]
        valid = {
            i: x.masked_fill(~active[..., None], 0) for i, x in taps.items()
        }
        self._append(
            ids, starts, self.head.condition(valid, starts[:, None] + lanes),
            acc.counts,
        )
        self._save_taps(view, taps, acc.counts)
