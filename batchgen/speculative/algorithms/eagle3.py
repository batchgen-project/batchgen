"""EAGLE-3 feature fusion and single-layer autoregressive chain drafting."""

from dataclasses import dataclass

import torch
from torch import nn

from batchgen.contracts.spec_algorithm import SpecCapability
from batchgen.speculative.algorithms.common import (
    Attention,
    AutoregressiveAlgorithm,
    GatedMLP,
    RMSNorm,
    checkpoint_state,
    preserve_module_shapes,
    project_target_logits,
    strict_load,
    validate_dimensions,
)

MODULE_CONTRACT = {
    "purpose": "Draft EAGLE-3 chains with arbitrary target taps and optional mapped vocabulary.",
    "state_lifetime": "round",
    "owned_mutable_state": (
        "Eagle3DraftHead.fc",
        "Eagle3DraftHead.layers",
        "Eagle3DraftHead.lm_head",
    ),
    "allowed_collaborators": (
        "batchgen.contracts.spec_algorithm",
        "batchgen.speculative.algorithms.common",
    ),
}


@dataclass(frozen=True)
class Eagle3Config:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    draft_vocab_size: int = 0
    hidden_state_layers: tuple[int, ...] = (1, 17, 32)
    max_draft_k: int = 3
    rope_theta: float = 500000.0
    rope_scaling_factor: float = 1.0
    rms_norm_eps: float = 1e-6
    rope_type: str = "llama3"
    rope_original_context: int = 8192
    rope_low_freq_factor: float = 1.0
    rope_high_freq_factor: float = 4.0
    num_hidden_layers: int = 1
    attention_bias: bool = False
    use_aux_hidden_state: bool = True
    use_input_layernorm_in_first_layer: bool = True
    use_last_layernorm: bool = True
    use_mtp_layernorm: bool = False

    def __post_init__(self):
        validate_dimensions(self)
        if type(self.num_hidden_layers) is not int or self.num_hidden_layers != 1:
            raise ValueError("EAGLE-3 requires exactly one draft decoder layer")
        for name, supported in (
            ("use_aux_hidden_state", True),
            ("use_input_layernorm_in_first_layer", True),
            ("use_last_layernorm", True),
            ("use_mtp_layernorm", False),
        ):
            if getattr(self, name) is not supported:
                raise ValueError(f"unsupported EAGLE-3 {name}: expected {supported}")
        if type(self.attention_bias) is not bool:
            raise ValueError("attention_bias must be boolean")
        if type(self.vocab_size) is not int or self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if (
            type(self.draft_vocab_size) is not int
            or not 0 <= self.draft_vocab_size <= self.vocab_size
        ):
            raise ValueError("invalid draft vocabulary size")
        if type(self.max_draft_k) is not int or self.max_draft_k < 1:
            raise ValueError("max_draft_k must be positive")
        if self.rope_theta <= 0 or self.rope_scaling_factor <= 0:
            raise ValueError("invalid RoPE configuration")


class Eagle3Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.hidden_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, 2 * cfg.hidden_size)
        self.post_attention_layernorm = RMSNorm(
            cfg.hidden_size, cfg.rms_norm_eps
        )
        self.mlp = GatedMLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, hidden, embed, positions, context):
        inputs = torch.cat(
            (self.input_layernorm(embed), self.hidden_norm(hidden)), dim=-1
        )
        update, k, v = self.self_attn(inputs, positions, context=context)
        hidden = hidden + update
        return hidden + self.mlp(self.post_attention_layernorm(hidden)), k, v


class Eagle3DraftHead(nn.Module):
    @preserve_module_shapes()
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.fc = nn.Linear(
            len(cfg.hidden_state_layers) * cfg.hidden_size,
            cfg.hidden_size,
            bias=False,
        )
        self.layers = nn.ModuleList([Eagle3Decoder(cfg)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = (
            nn.Linear(cfg.hidden_size, cfg.draft_vocab_size, bias=False)
            if cfg.draft_vocab_size
            else None
        )
        if cfg.draft_vocab_size:
            self.register_buffer(
                "d2t", torch.arange(cfg.draft_vocab_size, dtype=torch.int64)
            )
            inverse = torch.full((cfg.vocab_size,), -1, dtype=torch.int64)
            inverse[: cfg.draft_vocab_size] = torch.arange(cfg.draft_vocab_size)
            self.register_buffer("t2d", inverse)

    def fuse(self, taps):
        return self.fc(
            torch.cat([taps[l] for l in self.cfg.hidden_state_layers], dim=-1)
        )

    def step(self, hidden, embedded, positions, *, context=None, metadata=None):
        return self.layers[0](hidden, embedded, positions, context)

    def project(self, hidden, target_lm_head):
        hidden = self.norm(hidden)
        if self.lm_head is None:
            return project_target_logits(hidden, target_lm_head, self.cfg.vocab_size)
        logits = self.lm_head(hidden)
        # Scatter logits before normalization so absent target tokens have zero mass.
        global_logits = torch.full(
            (*logits.shape[:-1], self.cfg.vocab_size),
            float("-inf"),
            dtype=logits.dtype,
            device=logits.device,
        )
        return global_logits.scatter(-1, self.d2t.expand_as(logits), logits)

    def greedy_project(self, hidden, target_lm_head):
        """Global argmax without a global-vocabulary allocation, including ties."""
        hidden = self.norm(hidden)
        if self.lm_head is None:
            return project_target_logits(hidden, target_lm_head, self.cfg.vocab_size).argmax(-1)
        logits = self.lm_head(hidden)
        maximum = logits.amax(-1, keepdim=True)
        # Full-vocabulary argmax breaks ties by target ID, not draft ID. NaN
        # logits have the same priority as torch.argmax's first NaN entry.
        nan = logits.isnan()
        winners = torch.where(nan.any(-1, keepdim=True), nan, logits == maximum)
        tokens = torch.where(winners, self.d2t, self.cfg.vocab_size).amin(-1)
        # If every logit is -inf, absent target entries tie as well.
        return torch.where(maximum.squeeze(-1) == -torch.inf, 0, tokens)

    def forward(
        self,
        taps,
        token_ids,
        positions,
        *,
        target_embed_tokens,
        target_lm_head=None,
        context=None,
    ):
        hidden, k, v = self.step(
            self.fuse(taps),
            target_embed_tokens(token_ids),
            positions,
            context=context,
        )
        return self.project(hidden, target_lm_head), hidden, k, v

    def validate_maps(self):
        if self.lm_head is None:
            return
        torch._assert_async(
            ((self.d2t >= 0) & (self.d2t < self.cfg.vocab_size)).all(),
            "d2t out of range",
        )
        sorted_ids = self.d2t.sort().values
        torch._assert_async(
            (sorted_ids[1:] > sorted_ids[:-1]).all(), "d2t must be one-to-one"
        )
        expected = torch.full_like(self.t2d, -1).scatter(
            0,
            self.d2t,
            torch.arange(self.cfg.draft_vocab_size, device=self.d2t.device),
        )
        torch._assert_async(
            (self.t2d == expected).all(), "t2d must be the inverse of d2t"
        )


class Eagle3Algorithm(AutoregressiveAlgorithm):
    name = "eagle3"
    config_type = Eagle3Config

    @property
    def capability(self):
        cfg = self.cfg
        return SpecCapability(
            max_draft_k=cfg.max_draft_k,
            requires_hidden_states=True,
            hidden_state_layers=cfg.hidden_state_layers,
            requires_target_embed_ref=True,
            requires_target_lm_head_ref=cfg.draft_vocab_size == 0,
            has_draft_kv=True,
            draft_kv_layers=1,
        )

    def load(self, engine, draft_path=None, cfg=None):
        supplied = self._configure(engine, cfg)
        head = Eagle3DraftHead(self.cfg).to(
            device=self.device, dtype=self.dtype
        )
        state = checkpoint_state(draft_path, supplied)
        normalized = {}
        for name, tensor in state.items():
            key = "layers.0." + name[len("midlayer."):] if name.startswith("midlayer.") else name
            if key in normalized:
                raise ValueError(f"duplicate EAGLE-3 checkpoint key after normalization: {key}")
            normalized[key] = tensor
        strict_load(head, normalized)
        head.validate_maps()
        self.head = head
        self._loaded = True
