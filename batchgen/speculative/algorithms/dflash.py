"""GQA DFlash and causal MLA DFlash2 blocks conditioned on target hidden taps."""

from dataclasses import dataclass

import torch
from torch import nn

from batchgen.contracts.spec_algorithm import (
    CaptureSpec, DraftParallelLayout, SpecCapability, SpecDraftPlan,
)
from batchgen.speculative.accept import assert_valid_logits
from batchgen.speculative.algorithms.common import (
    AlgorithmBase,
    Attention,
    DraftMLAAttention,
    GatedMLP,
    RMSNorm,
    checkpoint_state,
    preserve_module_shapes,
    project_target_logits,
    strict_load,
    validate_dimensions,
)

MODULE_CONTRACT = {
    "purpose": "Generate DFlash and DFlash2 blocks with cached target conditioning.",
    "state_lifetime": "round",
    "owned_mutable_state": (
        "DFlashBlockDrafter.layers",
        "DFlashBlockDrafter.norm",
        "DFlashBlockDrafter.fc",
        "DFlashBlockDrafter.hidden_norm",
    ),
    "allowed_collaborators": (
        "batchgen.contracts.spec_algorithm",
        "batchgen.speculative.accept",
        "batchgen.speculative.algorithms.common",
        "batchgen.speculative.algorithms.draft_kv",
    ),
}


@dataclass(frozen=True, kw_only=True)
class DFlashConfig:
    architecture: str = "DFlashDraftModel"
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
        if self.architecture != "DFlashDraftModel":
            raise ValueError(f"unknown DFlash architecture: {self.architecture}")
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
        return project_target_logits(hidden, target_lm_head, self.cfg.vocab_size)


class DFlashAlgorithm(AlgorithmBase):
    name = "dflash"
    config_type = DFlashConfig

    @property
    def capability(self):
        cfg = self.cfg
        return SpecCapability(
            prefill_history_mode="hidden_history",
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
        chunk = min(512, max(64, 4096 // len(view.state.batch_key)))
        for start in range(0, width, chunk):
            end = min(width, start + chunk)
            local = {}
            for layer, value in source.items():
                piece = value[:, start:end]
                pad_len = (end - start) - piece.shape[1]
                if pad_len > 0:
                    piece = torch.nn.functional.pad(piece, (0, 0, 0, pad_len))
                local[layer] = piece.to(self.device, non_blocking=True)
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


@dataclass(frozen=True, kw_only=True)
class DFlash2Config:
    architecture: str = "DFlash2DraftModel"
    hidden_size: int = 7168
    intermediate_size: int = 14336
    num_attention_heads: int = 96
    num_layers: int = 5
    block_size: int = 5
    hidden_state_layers: tuple[int, ...] = (7, 23, 51, 67, 83, 91)
    aux_hidden_stream: str = "attn_res"
    capture_provenance: str = "moonshotai/Kimi-K3.1-Pro:DFlash2DraftModel"
    attention_mode: str = "mla"
    attention_window: int = 1024
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 32
    vocab_size: int = 163840
    draft_vocab_size: int = 163840
    mask_token_id: int = 163824
    rms_norm_eps: float = 1e-5
    rope_theta: float = 50000.0
    rope_type: str = "yarn"
    rope_scaling_factor: float = 32.0
    rope_original_context: int = 32768
    rope_beta_fast: float = 32.0
    rope_beta_slow: float = 1.0
    rope_mscale: float = 1.0
    rope_mscale_all_dim: float = 1.0
    rope_interleave: bool = True

    def __post_init__(self):
        for name in ("hidden_size", "intermediate_size", "num_attention_heads", "num_layers",
                     "block_size", "attention_window", "q_lora_rank", "kv_lora_rank",
                     "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "conv_kernel_size",
                     "conv_group_size", "selector_rank", "selector_top_k", "vocab_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.architecture != "DFlash2DraftModel" or self.attention_mode != "mla":
            raise ValueError("DFlash2DraftModel requires MLA")
        if self.aux_hidden_stream != "attn_res":
            raise ValueError("DFlash2 requires the attn_res target stream")
        if not self.hidden_state_layers or self.capture_spec.hidden_width != self.hidden_size:
            raise ValueError("DFlash2 requires ordered target features")
        if self.block_size < 2 or self.conv_kernel_size > self.block_size:
            raise ValueError("invalid DFlash2 block/convolution width")
        if self.hidden_size % self.conv_group_size:
            raise ValueError("conv_group_size must divide hidden_size")
        if self.qk_rope_head_dim % 2 or not self.rope_interleave or self.rope_type != "yarn":
            raise ValueError("DFlash2 requires even interleaved DeepSeek YaRN")
        if self.vocab_size != self.draft_vocab_size or self.selector_top_k > self.vocab_size:
            raise ValueError("DFlash2 requires the complete target vocabulary and valid selector top-k")
        if not 0 <= self.mask_token_id < self.vocab_size or not self.rms_norm_eps > 0:
            raise ValueError("invalid DFlash2 mask token or norm epsilon")

    @property
    def capture_spec(self):
        return CaptureSpec(self.hidden_state_layers, self.aux_hidden_stream,
                           self.hidden_size, self.capture_provenance)


class DFlashGroupedConv(nn.Module):
    """Dynamic depthwise causal convolution confined to each proposal block."""

    def __init__(self, hidden_size, block_size, taps=2, group_size=16):
        super().__init__()
        if hidden_size % group_size or not 1 <= taps <= block_size:
            raise ValueError("invalid grouped block convolution geometry")
        self.block_size, self.taps = block_size, taps
        self.group_size, self.num_groups = group_size, hidden_size // group_size
        self.base_kernel = nn.Parameter(torch.zeros(2, taps, hidden_size))
        with torch.no_grad():
            self.base_kernel[:, 0].fill_(1)
        self.kernel_projection = nn.Linear(hidden_size, 2 * taps * self.num_groups, bias=False)

    def _convolve(self, hidden, delta, side):
        if hidden.ndim != 3 or hidden.shape[1] != self.block_size:
            raise ValueError("convolution requires [B,block_size,H]")
        blocks = hidden.unflatten(-1, (self.num_groups, self.group_size))
        coefficients = self.base_kernel[side].reshape(self.taps, self.num_groups, self.group_size) + delta.unsqueeze(-1)
        out = coefficients[:, :, 0] * blocks
        for tap in range(1, self.taps):
            shifted = torch.nn.functional.pad(blocks[:, :-tap], (0, 0, 0, 0, tap, 0))
            out = out + coefficients[:, :, tap] * shifted
        return out.flatten(-2)

    def prepare(self, hidden):
        coefficients = self.kernel_projection(hidden).reshape(*hidden.shape[:-1], 2, self.taps, self.num_groups)
        return self._convolve(hidden, coefficients[:, :, 0], 0), coefficients[:, :, 1]

    def finish(self, hidden, coefficients):
        return self._convolve(hidden, coefficients, 1)


class DFlash2Layer(nn.Module):
    def __init__(self, cfg, *, layout, reduce=None):
        super().__init__()
        if cfg.intermediate_size % layout.tp_size:
            raise ValueError("draft MLP width must divide the TP layout")
        self.layout, self.reduce = layout, reduce
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = DraftMLAAttention(cfg, layout=layout, reduce=reduce)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = GatedMLP(cfg.hidden_size, cfg.intermediate_size // layout.tp_size)
        self.attention_conv = DFlashGroupedConv(cfg.hidden_size, cfg.block_size, cfg.conv_kernel_size, cfg.conv_group_size)
        self.mlp_conv = DFlashGroupedConv(cfg.hidden_size, cfg.block_size, cfg.conv_kernel_size, cfg.conv_group_size)

    def forward(self, hidden, positions, context):
        branch, coefficients = self.attention_conv.prepare(self.input_layernorm(hidden))
        hidden = hidden + self.attention_conv.finish(self.self_attn(branch, positions, context=context), coefficients)
        branch, coefficients = self.mlp_conv.prepare(self.post_attention_layernorm(hidden))
        output = self.mlp(branch)
        if self.layout.tp_size > 1:
            output = self.reduce(output)
        return hidden + self.mlp_conv.finish(output, coefficients)


class DFlash2CandidateSelector(nn.Module):
    """Adjacent conditional proposals over the target head's global top-k IDs."""

    def __init__(self, cfg):
        super().__init__()
        self.top_k, self.vocab_size = cfg.selector_top_k, cfg.vocab_size
        self.hidden_projection = nn.Linear(cfg.hidden_size, cfg.selector_rank, bias=False)
        self.predecessor_codebook = nn.Parameter(torch.zeros(cfg.vocab_size, cfg.selector_rank))
        self.successor_codebook = nn.Parameter(torch.zeros(cfg.vocab_size, cfg.selector_rank))

    def forward(self, hidden, logits, anchors, *, temperature, uniform, greedy,
                sampling="stochastic"):
        # The host admission mode is shared with sampling and acceptance. A
        # mixed batch must retain the original distributions and uniform draws.
        if sampling not in ("greedy", "stochastic"):
            raise ValueError("invalid selector sampling mode")
        batch, width = logits.shape[:2]
        if logits.shape != (batch, width, self.vocab_size) or hidden.shape[:2] != (batch, width):
            raise ValueError("selector requires global logits and one hidden vector per position")
        assert_valid_logits(logits)
        unary, candidates = logits.float().topk(self.top_k, dim=-1)
        projected = self.hidden_projection(hidden)
        previous = anchors
        tokens, distributions = [], []
        for step in range(width):
            successor = self.successor_codebook[candidates[:, step]]
            predecessor = self.predecessor_codebook[previous] * projected[:, step]
            scores = unary[:, step] + torch.einsum("br,bcr->bc", predecessor, successor).float()
            assert_valid_logits(scores)
            if sampling == "greedy":
                index = scores.argmax(-1)
            else:
                row_greedy = greedy | (temperature <= 0)
                safe_temp = torch.where(row_greedy, torch.ones_like(temperature), temperature)
                row_max = scores.amax(dim=-1, keepdim=True)
                safe_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
                shifted_scores = scores - safe_max
                probabilities = (shifted_scores / safe_temp[:, None]).softmax(-1)
                cdf = probabilities.cumsum(-1)
                total = cdf[..., -1:]
                # Keep draws strictly below the FP32 total, skipping zero mass.
                draws = torch.minimum(
                    uniform((batch, 1), device=logits.device) * total,
                    torch.nextafter(total, torch.zeros_like(total)),
                )
                index = (cdf <= draws).sum(-1).clamp_max(self.top_k - 1)
                index = torch.where(row_greedy, scores.argmax(-1), index)
                point_mass = torch.zeros_like(probabilities).scatter(-1, index[:, None], 1.0)
                probabilities = torch.where(row_greedy[:, None], point_mass, probabilities)
                distributions.append(torch.zeros_like(logits[:, step], dtype=torch.float32).scatter(-1, candidates[:, step], probabilities))
            previous = candidates[:, step].gather(-1, index[:, None]).squeeze(-1)
            tokens.append(previous)
        if not width:
            return anchors.new_empty((batch, 0)), (None if sampling == "greedy" else
                    logits.new_empty((batch, 0, self.vocab_size), dtype=torch.float32))
        return torch.stack(tokens, 1), (torch.stack(distributions, 1) if distributions else None)


_SINGLE_RANK_DRAFT_LAYOUT = DraftParallelLayout(1, 0)


class DFlash2BlockDrafter(nn.Module):
    @preserve_module_shapes()
    def __init__(self, cfg, *, layout=_SINGLE_RANK_DRAFT_LAYOUT, reduce=None):
        super().__init__()
        self.cfg, self.layout = cfg, layout
        self.fc = nn.Linear(len(cfg.hidden_state_layers) * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.hidden_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.layers = nn.ModuleList([DFlash2Layer(cfg, layout=layout, reduce=reduce) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.candidate_selector = DFlash2CandidateSelector(cfg)

    def condition(self, taps, positions, cache, seq_ids, counts):
        context = self.hidden_norm(self.fc(torch.cat([taps[i] for i in self.cfg.hidden_state_layers], -1)))
        for index, layer in enumerate(self.layers):
            latent, rope_key = layer.self_attn.project_kv(context, positions)
            cache.append(seq_ids, index, latent, rope_key, counts=counts.to(torch.int64), positions=positions)

    def forward(self, token_ids, positions, *, target_embed_tokens, target_lm_head, cache, seq_ids):
        hidden = target_embed_tokens(token_ids)
        for index, layer in enumerate(self.layers):
            hidden = layer(hidden, positions, cache.slice_rows(seq_ids, index))
        hidden = self.norm(hidden)
        batch, width, dim = hidden.shape
        logits = target_lm_head(hidden.reshape(batch * width, 1, dim))
        if logits.numel() != batch * width * self.cfg.vocab_size:
            raise ValueError("target lm_head must return every block position and global vocabulary")
        return hidden, logits.reshape(batch, width, self.cfg.vocab_size)


def dflash2_checkpoint_shapes(cfg):
    """Full checkpoint schema, independent of the rank-local allocation."""
    with torch.device("meta"):
        head = DFlash2BlockDrafter(cfg)
    return {key: tuple(value.shape) for key, value in head.state_dict().items()}


def load_dflash2_weights(head, *, path=None, state=None):
    """Validate every full tensor before slicing any TP weight or copying data."""
    from contextlib import nullcontext
    from pathlib import Path
    from safetensors import safe_open

    if (path is None) == (state is None):
        raise ValueError("supply exactly one DFlash2 checkpoint path or state_dict")
    if path is not None:
        path = Path(path)
        path = path / "model.safetensors" if path.is_dir() else path
        if path.suffix != ".safetensors":
            raise ValueError("DFlash2 checkpoint must be safetensors")
    expected = dflash2_checkpoint_shapes(head.cfg)
    parameters = head.state_dict()
    dtype = next(iter(parameters.values())).dtype
    with (safe_open(str(path), framework="pt", device="cpu") if path is not None else nullcontext(state)) as source:
        if set(source.keys()) != set(expected):
            raise ValueError(f"checkpoint keys mismatch: missing={sorted(set(expected) - set(source.keys()))}, unexpected={sorted(set(source.keys()) - set(expected))}")
        for key, shape in expected.items():
            tensor = source.get_slice(key) if path is not None else source[key]
            actual_shape = tuple(tensor.get_shape()) if path is not None else tuple(tensor.shape)
            actual_dtype = {torch.bfloat16: "BF16", torch.float32: "F32"}[dtype] if path is not None else dtype
            stored_dtype = tensor.get_dtype() if path is not None else tensor.dtype
            if actual_shape != shape or actual_dtype != stored_dtype:
                raise ValueError(f"checkpoint shape/dtype mismatch for {key}")
        for key, target in parameters.items():
            tensor = source.get_slice(key) if path is not None else source[key]
            axis = (0 if key.endswith(("q_b_proj.weight", "kv_b_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight")) else
                    1 if key.endswith(("o_proj.weight", "mlp.down_proj.weight")) else None)
            index = [slice(None)] * len(expected[key])
            if axis is not None:
                size = expected[key][axis] // head.layout.tp_size
                index[axis] = slice(head.layout.tp_rank * size, (head.layout.tp_rank + 1) * size)
            value = tensor[tuple(index)]
            if value.shape != target.shape:
                raise ValueError(f"checkpoint TP shape mismatch for {key}")
            target.copy_(value)
    head.train(False).requires_grad_(False)


class DFlash2Algorithm(DFlashAlgorithm):
    config_type = DFlash2Config

    @property
    def cache_geometry(self):
        return self.cfg.kv_lora_rank, self.cfg.qk_rope_head_dim

    @property
    def capability(self):
        return SpecCapability(
            prefill_history_mode="hidden_history",
            max_draft_k=self.cfg.block_size - 1, requires_hidden_states=True,
            hidden_state_layers=self.cfg.hidden_state_layers, capture_spec=self.cfg.capture_spec,
            requires_target_embed_ref=True, requires_target_lm_head_ref=True,
            has_draft_kv=True, draft_kv_layers=self.cfg.num_layers, requires_draft_parallel_layout=True,
        )

    def load(self, engine, draft_path=None, cfg=None):
        from batchgen.speculative.algorithms.draft_kv import MLADraftKVCacheStore

        supplied = self._configure(engine, cfg)
        layout = getattr(engine, "draft_parallel_layout", None)
        if not isinstance(layout, DraftParallelLayout):
            raise ValueError("DFlash2 requires an explicit draft_parallel_layout")
        self.head = DFlash2BlockDrafter(self.cfg, layout=layout, reduce=getattr(engine, "draft_all_reduce", None)).to(device=self.device, dtype=self.dtype)
        load_dflash2_weights(self.head, path=draft_path, state=supplied)
        self.cache = MLADraftKVCacheStore(self.cfg.attention_window, rollback_tokens=self.cfg.block_size)
        self._loaded = True

    @torch.no_grad()
    def propose(self, view, hidden_taps, last_tokens):
        ids = self._begin(view)
        if not ids or view.draft_k == 0:
            return self._empty(len(ids), view.draft_k)
        block = torch.full((len(ids), self.cfg.block_size), self.cfg.mask_token_id, dtype=torch.int64, device=self.device)
        block[:, 0] = last_tokens
        positions = view.state.cache_seqlens[:, None].to(torch.int64) + torch.arange(self.cfg.block_size, device=self.device)
        hidden, logits = self.head(block, positions, target_embed_tokens=self.target_embed_tokens,
                                   target_lm_head=self.target_lm_head, cache=self.cache, seq_ids=ids)
        temperatures = torch.full((len(ids),), self.temperature, device=self.device)
        greedy = torch.full((len(ids),), self.sampling == "greedy", device=self.device, dtype=torch.bool)
        if self.sampling_parameters is not None:
            temperatures = self.sampling_parameters[0]
            greedy = temperatures <= 0
        tokens, probabilities = self.head.candidate_selector(
            hidden[:, 1:view.draft_k + 1], logits[:, 1:view.draft_k + 1], last_tokens,
            temperature=temperatures, uniform=self.uniform, greedy=greedy,
            sampling=self.sampling,
        )
        return SpecDraftPlan(view.draft_k, tokens, probabilities)
