"""Single-forward non-causal block drafting conditioned on target hidden taps."""

from dataclasses import dataclass

import torch
from torch import nn

from batchgen.contracts.spec_algorithm import SpecCapability, SpecDraftPlan
from batchgen.speculative.algorithms.common import (
    AlgorithmBase,
    Attention,
    GatedMLP,
    RMSNorm,
    checkpoint_state,
    preserve_module_shapes,
    strict_load,
    validate_dimensions,
)

MODULE_CONTRACT = {
    "purpose": "Generate DFlash blocks with cached target conditioning and one non-causal forward.",
    "state_lifetime": "round",
    "owned_mutable_state": (
        "DFlashBlockDrafter.layers",
        "DFlashBlockDrafter.norm",
        "DFlashBlockDrafter.fc",
        "DFlashBlockDrafter.hidden_norm",
    ),
    "allowed_collaborators": (
        "batchgen.contracts.spec_algorithm",
        "batchgen.speculative.algorithms.common",
    ),
}


@dataclass(frozen=True, kw_only=True)
class DFlashConfig:
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    num_layers: int = 5
    block_size: int = 16
    hidden_state_layers: tuple[int, ...] = (3, 9, 17, 25, 32)
    mask_token_id: int = 0
    sample_from_anchor: bool = True
    fused_context: bool = False
    attention_bias: bool = False
    use_qk_norm: bool = False
    rms_norm_eps: float = 1e-6
    vocab_size: int = 201088
    rope_theta: float = 10000.0
    rope_scaling_factor: float = 1.0
    rope_type: str = "linear"
    rope_original_context: int = 8192
    rope_low_freq_factor: float = 1.0
    rope_high_freq_factor: float = 4.0
    rope_beta_fast: float = 32.0
    rope_beta_slow: float = 1.0
    rope_truncate: bool = True
    rope_attention_factor: float | None = None

    def __post_init__(self):
        validate_dimensions(self)
        if (
            type(self.num_layers) is not int
            or self.num_layers < 1
        ):
            raise ValueError("num_layers must be positive")
        if not self.fused_context and len(self.hidden_state_layers) != self.num_layers:
            raise ValueError("one target tap is required per unfused DFlash layer")
        if type(self.block_size) is not int or self.block_size < 2:
            raise ValueError(
                "block_size must include an anchor and at least one draft"
            )
        if type(self.vocab_size) is not int or self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if (
            type(self.mask_token_id) is not int
            or not 0 <= self.mask_token_id < self.vocab_size
        ):
            raise ValueError("mask token outside vocabulary")
        for name in ("sample_from_anchor", "fused_context", "attention_bias", "use_qk_norm"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")


class DFlashLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if not cfg.fused_context:
            self.context_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(
            cfg.hidden_size, cfg.rms_norm_eps
        )
        self.mlp = GatedMLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, hidden, positions, context):
        update, _, _ = self.self_attn(
            self.input_layernorm(hidden),
            positions,
            context=context,
            causal=False,
        )
        hidden = hidden + update
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class DFlashBlockDrafter(nn.Module):
    @preserve_module_shapes()
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        if cfg.fused_context:
            self.fc = nn.Linear(
                len(cfg.hidden_state_layers) * cfg.hidden_size, cfg.hidden_size, bias=False
            )
            self.hidden_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.layers = nn.ModuleList(
            [DFlashLayer(cfg) for _ in range(cfg.num_layers)]
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def condition(self, taps, positions, cache, seq_ids, counts):
        if self.cfg.fused_context:
            target_hidden = self.hidden_norm(self.fc(torch.cat(
                [taps[tap] for tap in self.cfg.hidden_state_layers], dim=-1
            )))
        for index, layer in enumerate(self.layers):
            context = (target_hidden if self.cfg.fused_context else
                       layer.context_norm(taps[self.cfg.hidden_state_layers[index]]))
            k, v = layer.self_attn.project_kv(context, positions)
            cache.append(seq_ids, index, k, v, counts=counts)

    def forward(
        self,
        token_ids,
        positions,
        *,
        target_embed_tokens,
        target_lm_head,
        cache,
        seq_ids,
    ):
        hidden = target_embed_tokens(token_ids)
        for index, layer in enumerate(self.layers):
            hidden = layer(
                hidden, positions, cache.slice_rows(seq_ids, index)
            )
        hidden = self.norm(hidden)
        batch, width, dim = hidden.shape
        logits = target_lm_head(hidden.reshape(batch * width, 1, dim))
        if logits.numel() != batch * width * self.cfg.vocab_size:
            raise ValueError("target lm_head must preserve every block position")
        return logits.reshape(batch, width, self.cfg.vocab_size)


class DFlashAlgorithm(AlgorithmBase):
    name = "dflash"
    config_type = DFlashConfig

    @property
    def capability(self):
        cfg = self.cfg
        return SpecCapability(
            max_draft_k=cfg.block_size - 1,
            requires_hidden_states=True,
            hidden_state_layers=cfg.hidden_state_layers,
            requires_target_embed_ref=True,
            requires_target_lm_head_ref=True,
            has_draft_kv=True,
            draft_kv_layers=cfg.num_layers,
        )

    def load(self, engine, draft_path=None, cfg=None):
        supplied = self._configure(engine, cfg)
        head = DFlashBlockDrafter(self.cfg).to(
            device=self.device, dtype=self.dtype
        )
        strict_load(head, checkpoint_state(draft_path, supplied))
        self.head = head
        self._loaded = True

    @torch.no_grad()
    def on_prefill(self, view, hidden_taps, first_tokens):
        taps, counts = self._prime(view, hidden_taps)
        if not view.state.batch_key:
            return
        source = getattr(view, "host_hidden_taps", taps)
        width = getattr(view, "history_width", next(iter(taps.values())).shape[1])
        chunk = max(1, 512 // len(view.state.batch_key))
        for start in range(0, width, chunk):
            end = min(width, start + chunk)
            local = {layer: torch.nn.functional.pad(value[:, start:end],
                     (0, 0, 0, end - start - value[:, start:end].shape[1])).to(self.device)
                     for layer, value in source.items()}
            positions = torch.arange(start, end, device=self.device)[None].expand(len(view.state.batch_key), -1)
            self.head.condition(local, positions, self.cache, view.state.batch_key,
                                (counts - start).clamp(min=0, max=end - start))

    @torch.no_grad()
    def propose(self, view, hidden_taps, last_tokens):
        ids = self._begin(view)
        if not ids or view.draft_k == 0:
            return self._empty(len(ids), view.draft_k)
        block = torch.full(
            (len(ids), self.cfg.block_size),
            self.cfg.mask_token_id,
            dtype=torch.int64,
            device=self.device,
        )
        block[:, 0] = last_tokens
        positions = view.state.cache_seqlens[:, None].to(
            torch.int64
        ) + torch.arange(self.cfg.block_size, device=self.device)
        logits = self.head(
            block,
            positions,
            target_embed_tokens=self.target_embed_tokens,
            target_lm_head=self.target_lm_head,
            cache=self.cache,
            seq_ids=ids,
        )
        start = 0 if self.cfg.sample_from_anchor else 1
        tokens, probs = self._sample(logits[:, start : start + view.draft_k])
        return SpecDraftPlan(view.draft_k, tokens, probs)

    @torch.no_grad()
    def on_commit(self, view, acc, verify):
        ids = self._end(view)
        if not ids:
            return
        taps = self._taps(verify.hidden_taps, len(ids))
        if any(x.shape[1] != view.draft_k + 1 for x in taps.values()):
            raise ValueError("verify hidden taps must have K+1 positions")
        positions = view.state.cache_seqlens[:, None].to(
            torch.int64
        ) + torch.arange(view.draft_k + 1, device=self.device)
        self.head.condition(taps, positions, self.cache, ids, acc.counts)
        self._save_taps(view, taps, acc.counts)
