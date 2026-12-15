"""Eager CPU DSpark reference. Only verified target features enter persistent KV."""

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
    preserve_module_shapes,
    project_target_logits,
)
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
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    rms_norm_eps: float = 1e-20
    markov_rank: int = 256
    n_routed_experts: int = 128
    num_experts_per_tok: int = 3
    moe_intermediate_size: int = 2304
    swiglu_limit: float = 10.0
    noise_token_id: int = 128799
    target_layer_ids: tuple = (37, 38, 39)
    block_size: int = 5
    num_nextn_predict_layers: int = 3
    sliding_window: int = 128

    @property
    def hidden_state_layers(self):
        return self.target_layer_ids

    def __post_init__(self):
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


def rotary(x, positions, dim, inverse=False):
    freq = 1.0 / (
        10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    )
    angle = positions[..., None] * freq
    phase = torch.polar(torch.ones_like(angle), angle)
    if x.ndim == 4:
        phase = phase.unsqueeze(2)
    z = torch.view_as_complex(x[..., -dim:].float().unflatten(-1, (-1, 2)))
    rotated = torch.view_as_real(
        z * (phase.conj() if inverse else phase)
    ).flatten(-2)
    return torch.cat((x[..., :-dim], rotated.to(x.dtype)), -1)


def attend(q, kv, sink, lengths):
    """Online softmax with 64-key tiles and a zero-valued learned sink."""
    # Pack the draft immediately after the live prefix, as in sparse top-k.
    # Gaps would change BF16 rounding at the 64-key softmax tile boundary.
    window = kv.size(1) - q.size(1)
    live = lengths.clamp_max(window)[:, None]
    slots = torch.arange(kv.size(1))
    visible = slots < live + q.size(1)
    indices = torch.where(slots < live, slots, window + slots - live)
    kv = kv.gather(
        1,
        indices.masked_fill(~visible, 0)
        .unsqueeze(-1)
        .expand(-1, -1, kv.size(-1)),
    )
    scores = (
        torch.einsum("bshd,btd->bsht", q.float(), kv.float())
        * q.size(-1) ** -0.5
    )
    scores.masked_fill_(~visible[:, None, None], -torch.inf)
    maximum = torch.full_like(scores[..., :1], -1e30)
    total = torch.zeros_like(maximum)
    output = torch.zeros_like(q, dtype=torch.float32)
    for tile, values in zip(scores.split(64, -1), kv.split(64, 1)):
        new = torch.maximum(maximum, tile.amax(-1, keepdim=True))
        factor = (maximum - new).exp()
        probs = (tile - new).exp()
        total = total * factor + probs.sum(-1, keepdim=True)
        output = output * factor + torch.einsum(
            "bsht,btd->bshd", probs.to(q.dtype).float(), values.float()
        )
        maximum = new
    return (output / (total + (sink[None, None, :, None] - maximum).exp())).to(
        q.dtype
    )


class DSparkAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cfg = c
        h, d = c.num_attention_heads, c.head_dim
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
                self.kv_norm(self.wkv(x)), positions, self.cfg.qk_rope_head_dim
            )
        )

    def forward(self, x, positions, ring):
        c = self.cfg
        q = self.wq_b(self.q_norm(self.wq_a(x))).unflatten(
            -1, (c.num_attention_heads, c.head_dim)
        )
        q = rotary(q, positions, c.qk_rope_head_dim)
        kv = torch.cat((ring, self.project_kv(x, positions)), 1)
        out = attend(q, kv, self.attn_sink, positions[:, 0])
        out = rotary(out, positions, c.qk_rope_head_dim, True).reshape(
            *x.shape[:2], c.o_groups, -1
        )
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
        weights = weights * 1.5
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
        flat = x.flatten(2).float()
        mix = F.linear(flat, fn) * torch.rsqrt(
            flat.square().mean(-1, keepdim=True) + c.rms_norm_eps
        )
        pre, post, comb = (
            mix * scale.repeat_interleave(torch.tensor([h, h, h * h])) + base
        ).split([h, h, h * h], -1)
        comb = comb.unflatten(-1, (h, h)).softmax(-1) + eps
        for i in range(c.hc_sinkhorn_iters):
            if i:
                comb = comb / (comb.sum(-1, keepdim=True) + eps)
            comb = comb / (comb.sum(-2, keepdim=True) + eps)
        return pre.sigmoid() + eps, 2 * post.sigmoid(), comb

    def forward(self, x, pre, positions, ring):
        for name in ("attn", "ffn"):
            next_pre, post, comb = self.mixes(x, name)
            hidden = getattr(self, name + "_norm")(collapse(x, pre))
            y = (
                self.attn(hidden, positions, ring)
                if name == "attn"
                else self.ffn(hidden)
            )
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
            linear = BlockLinear(weight, scale)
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
                    ".gate.bias",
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
        ids = tokens.new_full((len(tokens), c.block_size), c.noise_token_id)
        ids[:, 0] = tokens
        positions = starts[:, None] + torch.arange(c.block_size)
        x = embed(ids).unsqueeze(2).expand(-1, -1, c.hc_mult, -1)
        pre = torch.zeros(x.shape[:-1], dtype=torch.float32)
        pre[:, :, 0] = 1.0
        for i, layer in enumerate(self.mtp):
            x, pre = layer(x, pre, positions, rings[:, i])
        last = self.mtp[-1]
        hidden = collapse(x, pre)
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


class DSparkAlgorithm(AlgorithmBase):
    name = "dspark"
    config_type = DSparkConfig

    @property
    def capability(self):
        c = self.cfg if self.cfg is not None else DSparkConfig()
        return SpecCapability(
            max_draft_k=c.block_size,
            requires_hidden_states=True,
            hidden_state_layers=c.target_layer_ids,
            uses_target_embedded_weights=True,
            requires_target_embed_ref=True,
            requires_target_lm_head_ref=True,
            has_draft_kv=True,
            draft_kv_layers=c.num_nextn_predict_layers,
            capture_spec=CaptureSpec(
                c.target_layer_ids,
                "pre_layer_hc_mean",
                c.hidden_size,
                "deepseek-v41-dspark",
            ),
            prefill_history_mode="hidden_history",
        )

    @property
    def cache_geometry(self):
        return 1, self.cfg.head_dim

    def load(self, engine, draft_path=None, cfg=None):
        if draft_path is not None:
            raise ValueError("DSpark uses embedded mtp weights")
        if self.cfg is None and (
            not cfg or isinstance(cfg, dict) and set(cfg) == {"state_dict"}
        ):
            self.cfg = DSparkConfig()
        state = self._configure(engine, cfg)
        if self.device.type != "cpu":
            raise ValueError("DSpark eager reference requires CPU")
        if state is None:
            state = getattr(engine, "mtp_state_dict", None)
        if not state:
            raise ValueError("DSpark requires mtp_state_dict")
        self.head = DSparkDraft.from_checkpoint(self.cfg, state, self.dtype)
        self.cache = DSparkRing(self.cfg, self.dtype)
        self._loaded = True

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
            min(width, self.cfg.sliding_window)
        )
        history = {}
        for layer in self.cfg.target_layer_ids:
            values = source[layer]
            if values.size(1) < counts.max():
                raise ValueError("missing target history")
            history[layer] = values.gather(
                1,
                torch.minimum(positions, counts[:, None] - 1)
                .unsqueeze(-1)
                .expand(-1, -1, self.cfg.hidden_size),
            )
        self.cache.stage(ids, starts, self.head.condition(history, positions))
        self.cache.commit_accepted(counts - starts)

    @torch.no_grad()
    def propose(self, view, hidden_taps, last_tokens):
        ids = self._begin(view)
        if not ids or not view.draft_k:
            return self._empty(len(ids), view.draft_k)
        rings = torch.stack([self.cache.rows[sid] for sid in ids])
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
        lanes = torch.arange(width)
        # Inactive verification positions may contain arbitrary padding, including NaNs.
        active = lanes < acc.counts[:, None]
        valid = {
            i: x.masked_fill(~active[..., None], 0) for i, x in taps.items()
        }
        self.cache.stage(
            ids, starts, self.head.condition(valid, starts[:, None] + lanes)
        )
        self.cache.commit_accepted(acc.counts)
        self._save_taps(view, taps, acc.counts)
