"""DeepSeek V4.1 Flash, single-rank eager CPU reference for target verification."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from batchgen.contracts.spec_algorithm import (
    CapturedHiddenStates,
    CaptureSpec,
    SpecVerifyResult,
)
from batchgen.runtime.utils import preserve_module_shapes
from batchgen_kernels.ue8m0 import decode_ue8m0

from .csa2 import (
    BlockProjection,
    DeepSeekV41CSA2Attention,
    DeepSeekV41MultiPoolKVState,
    fp32_linear,
)
from .engram import (
    DeepSeekV41EngramModule,
    DeepSeekV41EngramTokenizerMap,
    EngramLayout,
    HostEmbedding,
    NgramHashState,
)
from .tensor_contract import BackboneConfig, convert_checkpoint
from .vision import (
    DeepSeekV41Aligner,
    DeepSeekV41VisionTower,
    RMSNorm,
    merge_image_embeddings,
)

MODULE_CONTRACT = {
    "purpose": "Run the V4.1 target backbone and expose pre-layer HC taps and logits.",
    "state_lifetime": "phase",
    "owned_mutable_state": (
        "DeepSeekV41FlashForCausalLM.layers",
        "DeepSeekV41FlashForCausalLM.kv_state",
        "DeepSeekV41FlashForCausalLM.mtp_state_dict",
    ),
    "allowed_collaborators": (
        "batchgen.contracts.spec_algorithm",
        "batchgen.models.deepseek.deepseekv41_flash.csa2",
        "batchgen.models.deepseek.deepseekv41_flash.engram",
        "batchgen.models.deepseek.deepseekv41_flash.tensor_contract",
        "batchgen.models.deepseek.deepseekv41_flash.vision",
        "batchgen.runtime.utils",
        "batchgen_kernels.ue8m0",
    ),
}


def make_identity_pre_mix(x, hc_mult):
    pre = x.new_zeros(*x.shape[:2], hc_mult, dtype=torch.float32)
    pre[..., 0] = 1
    return pre


def hc_split_sinkhorn(
    mixes, scale, base, hc_mult=4, sinkhorn_iters=20, eps=1e-6
):
    """Row softmax is already the first of the row normalizations."""
    h = hc_mult
    # Keep the affine projection together so sigmoid always sees the same
    # per-token stride, even for a multi-token verification chunk.
    factors = torch.cat(
        (scale[0].expand(h), scale[1].expand(h), scale[2].expand(h * h))
    )
    affine = mixes.float() * factors + base
    pre, post, comb = affine.split((h, h, h * h), -1)
    pre = pre.sigmoid() + eps
    post = 2 * post.sigmoid()
    comb = comb.unflatten(-1, (h, h)).softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def hc_pre(x, pre_mix):
    return (x.float() * pre_mix.unsqueeze(-1)).sum(2).to(x.dtype)


def hc_post(x, residual, post, comb):
    mixed = (comb.unsqueeze(-1) * residual.float().unsqueeze(-2)).sum(2)
    return (post.unsqueeze(-1) * x.float().unsqueeze(2) + mixed).to(x.dtype)


class DeepSeekV41Gate(nn.Module):
    """Correction biases affect selection only, including on image delimiters."""

    def __init__(self, config):
        super().__init__()
        c = BackboneConfig.from_config(config)
        self.topk = c.num_experts_per_tok
        self.route_scale = c.routed_scaling_factor
        self.weight = nn.Parameter(
            torch.empty(c.n_routed_experts, c.hidden_size, dtype=torch.float32)
        )
        nn.init.normal_(self.weight, std=c.hidden_size**-0.5)
        self.bias = nn.Parameter(
            torch.zeros(c.n_routed_experts, dtype=torch.float32)
        )
        self.bias_vl = (
            nn.Parameter(torch.zeros_like(self.bias))
            if c.vision_config
            else None
        )

    def forward(self, x, image_mask=None, *, prefill=True):
        scores = F.softplus(fp32_linear(x, self.weight, prefill=prefill)).sqrt()
        bias = self.bias
        if image_mask is not None and self.bias_vl is not None:
            bias = torch.where(image_mask.unsqueeze(-1), self.bias_vl, bias)
        indices = (scores + bias).topk(self.topk, -1).indices
        weights = scores.gather(-1, indices)
        if self.topk > 1:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        return weights * self.route_scale, indices


class _Expert(nn.Module):
    def __init__(self, c, routed):
        super().__init__()
        d, m = c.hidden_size, c.moe_intermediate_size
        self.w1 = BlockProjection(d, m, packed=routed)
        self.w2 = BlockProjection(m, d, packed=routed)
        self.w3 = BlockProjection(d, m, packed=routed)
        self.limit = c.swiglu_limit

    def forward(self, x, weight=None):
        gate = self.w1(x).float()
        up = self.w3(x).float()
        if self.limit > 0:
            gate = gate.clamp_max(self.limit)
            up = up.clamp(-self.limit, self.limit)
        hidden = F.silu(gate) * up
        if weight is not None:
            hidden = hidden * weight
        return self.w2(hidden.bfloat16())


class DeepSeekV41MoE(nn.Module):
    """Reference expert loop. Accumulate in global expert order in FP32."""

    def __init__(self, config):
        super().__init__()
        c = BackboneConfig.from_config(config)
        self.gate = DeepSeekV41Gate(c)
        self.experts = nn.ModuleList(
            _Expert(c, True) for _ in range(c.n_routed_experts)
        )
        self.shared_experts = _Expert(c, False)

    def forward(self, hidden, image_mask=None, *, prefill=True):
        weights, indices = self.gate(hidden, image_mask, prefill=prefill)
        x = hidden.reshape(-1, hidden.size(-1))
        weights = weights.reshape(-1, self.gate.topk)
        indices = indices.reshape_as(weights)
        y = torch.zeros_like(x, dtype=torch.float32)
        for expert_id, expert in enumerate(self.experts):
            rows, lanes = torch.where(indices == expert_id)
            if rows.numel():
                y[rows] += expert(x[rows], weights[rows, lanes, None])
        y += self.shared_experts(x)
        return y.view_as(hidden).to(hidden.dtype)


class _EngramRows(nn.Module):
    """Bind the two checkpoint tensors without materializing the dense table."""

    def __init__(self, rows, width):
        super().__init__()
        self.weight = nn.Buffer(
            torch.empty(rows, width, dtype=torch.float32)
            .uniform_(-4, 4)
            .to(torch.float8_e4m3fn)
        )
        self.scale = nn.Buffer(
            torch.full((rows, width // 32), 0.125, dtype=torch.float8_e8m0fnu)
        )

    def forward(self, ids):
        return HostEmbedding(self.weight, self.scale)(ids)


class DeepSeekV41Block(nn.Module):
    def __init__(self, config, layer_id, layout=None):
        super().__init__()
        c = self.config = BackboneConfig.from_config(config)
        h, d = c.hc_mult, c.hidden_size
        self.attn = DeepSeekV41CSA2Attention(c, layer_id)
        self.ffn = DeepSeekV41MoE(c)
        self.engram = None
        if layout is not None and layer_id in layout.layer_ids:
            idx = layout.layer_ids.index(layer_id)
            self.engram_index = idx
            cols = (
                (layout.max_ngram_size - 1) * layout.n_heads * layout.head_dim
            )
            self.engram = DeepSeekV41EngramModule(
                _EngramRows(layout.num_embeddings[idx], layout.head_dim),
                BlockProjection(cols, (h + 1) * d),
                d,
                h,
                c.rms_norm_eps,
            )
        for name in ("attn", "ffn"):
            setattr(self, name + "_norm", RMSNorm(d, c.rms_norm_eps))
            size = h * (h + 2)
            fn = torch.empty(size, h * d, dtype=torch.float32)
            nn.init.normal_(fn, std=(h * d) ** -0.5)
            setattr(self, "hc_" + name + "_fn", nn.Parameter(fn))
            setattr(
                self,
                "hc_" + name + "_scale",
                nn.Parameter(torch.ones(3, dtype=torch.float32)),
            )
            setattr(
                self,
                "hc_" + name + "_base",
                nn.Parameter(torch.zeros(size, dtype=torch.float32)),
            )

    def hc_mixes(self, x, name, *, prefill=True):
        c = self.config
        flat = x.flatten(2).float()
        fn, scale, base = (
            getattr(self, f"hc_{name}_{key}") for key in ("fn", "scale", "base")
        )
        projection = fp32_linear(flat, fn, prefill=prefill)
        mixes = projection * torch.rsqrt(
            flat.square().mean(-1, True) + c.rms_norm_eps
        )
        return hc_split_sinkhorn(
            mixes, scale, base, c.hc_mult, c.hc_sinkhorn_iters, c.hc_eps
        )

    def forward(self, x, pre_mix, chunk, image_mask=None):
        # Only pre crosses the sublayer boundary. Post and the residual
        # mixing matrix both belong to the sublayer that computed them.
        attn_pre, post, comb = self.hc_mixes(
            x, "attn", prefill=chunk.start == 0
        )
        y = self.attn(self.attn_norm(hc_pre(x, pre_mix)), chunk)
        x = hc_post(y, x, post, comb)
        ffn_pre, post, comb = self.hc_mixes(x, "ffn", prefill=chunk.start == 0)
        y = self.ffn(
            self.ffn_norm(hc_pre(x, attn_pre)),
            image_mask,
            prefill=chunk.start == 0,
        )
        return hc_post(y, x, post, comb), ffn_pre


class _Head(nn.Linear):
    def forward(self, x):
        return fp32_linear(x, self.weight)


class DeepSeekV41FlashForCausalLM(nn.Module):
    """CPU target. Forward returns full logits and DSpark-compatible hidden taps.

    Use from_checkpoint for real weights. Direct construction initializes a
    small synthetic model or, under torch.device("meta"), just its geometry.
    For verification call state.snapshot() before forward, then commit the
    accepted prefix on result.transaction, or roll it back.
    """

    model_name = "DeepSeek-V4.1-Flash-1214"
    has_linear_attention_state = False

    @preserve_module_shapes()
    def __init__(self, config, tokenizer=None, *, token_map=None):
        super().__init__()
        c = self.config = BackboneConfig.from_config(config)
        self.engram_layout = None
        if c.engram_layer_ids:
            self.engram_layout = EngramLayout.build(
                c.engram_layer_ids,
                c.engram_max_ngram_size,
                c.engram_n_heads,
                c.engram_head_dim,
                c.engram_vocab_size,
            )
            if c.engram_num_embeddings != self.engram_layout.num_embeddings:
                raise ValueError(
                    "Engram row counts do not match the hash layout"
                )
            if tokenizer is not None:
                if token_map is not None:
                    raise ValueError("supply either tokenizer or token_map")
                with torch.device("cpu"):
                    token_map = DeepSeekV41EngramTokenizerMap.from_tokenizer(
                        tokenizer,
                        c.engram_compressed_vocab_size,
                        c.engram_pad_token_id,
                    )
            if token_map is not None and (
                token_map.vocab_size != c.engram_compressed_vocab_size
                or token_map.token_map.ndim != 1
                or token_map.token_map.numel() < c.vocab_size
            ):
                raise ValueError("incompatible Engram token map")
            if token_map is None and not torch.empty(0).is_meta:
                raise ValueError("Engram requires a tokenizer or token_map")
        self.token_map = token_map
        self.embed = nn.Embedding(
            c.vocab_size, c.hidden_size, dtype=torch.bfloat16
        )
        self.layers = nn.ModuleList(
            DeepSeekV41Block(c, i, self.engram_layout)
            for i in range(c.num_hidden_layers)
        )
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.head = _Head(
            c.hidden_size, c.vocab_size, bias=False, dtype=torch.bfloat16
        )
        self.vision = None
        if c.vision_config is not None:
            self.vision = DeepSeekV41VisionTower(c.vision_config)
            self.aligner = DeepSeekV41Aligner(c.vision_config)
            for token in ("image_start", "image_end", "image_newline"):
                setattr(
                    self,
                    token,
                    nn.Parameter(
                        torch.randn(c.hidden_size, dtype=torch.bfloat16)
                    ),
                )
        self.capture_spec = CaptureSpec(
            c.dspark_target_layer_ids,
            "pre_layer_hc_mean",
            c.hidden_size,
            "deepseek-v41-dspark",
        )
        self.kv_state = None
        self.mtp_state_dict = {}

    @classmethod
    def from_checkpoint(cls, config, state, tokenizer=None, *, token_map=None):
        """Bind a complete HF state on CPU without a second copy of the weights."""
        c = BackboneConfig.from_config(config)
        converted = convert_checkpoint(state, c, require_complete=True)
        with torch.device("meta"):
            model = cls(c, tokenizer, token_map=token_map)
        if model.engram_layout and model.token_map is None:
            raise ValueError("Engram requires a tokenizer or token_map")
        model.mtp_state_dict = {
            k: converted.pop(k) for k in list(converted) if k.startswith("mtp.")
        }
        for key, template in model.state_dict().items():
            tensor = converted[key]
            dtype = template.dtype
            if tensor.shape != template.shape:
                raise ValueError(
                    f"invalid checkpoint shape for {key}: expected {tuple(template.shape)}"
                )
            if dtype == torch.float8_e8m0fnu:
                if tensor.dtype == torch.uint8:
                    tensor = tensor.view(dtype)
                elif tensor.dtype != dtype:
                    tensor = decode_ue8m0(tensor).to(dtype)
            elif dtype == torch.uint8:
                tensor = tensor.view(torch.uint8)
            elif dtype in (torch.float32, torch.bfloat16) and tensor.dtype in (
                torch.float32,
                torch.bfloat16,
            ):
                tensor = tensor.to(dtype)
            if tensor.dtype != dtype:
                raise ValueError(
                    f"invalid checkpoint dtype for {key}: expected {dtype}"
                )
            converted[key] = tensor
        model.load_state_dict(converted, strict=True, assign=True)
        return model.eval().requires_grad_(False)

    @property
    def device(self):
        return self.embed.weight.device

    @property
    def dtype(self):
        return self.embed.weight.dtype

    @property
    def target_embed_tokens(self):
        return self.embed

    @property
    def target_lm_head(self):
        return self.head

    @property
    def lm_head(self):
        return self.head

    def new_state(self, batch_size=1, max_seq_len=None):
        return DeepSeekV41MultiPoolKVState(self.config, batch_size, max_seq_len)

    def encode_image(self, patches, n_h, n_w):
        if self.vision is None:
            raise ValueError("model has no vision tower")
        features = self.vision(
            patches.to(self.vision.patch_embed.proj.weight), n_h, n_w
        )
        return self.aligner(features, n_h, n_w)

    def _hashes(self, ids, mask, chunk):
        # N-grams only need the last max_ngram_size - 1 committed ids. Work
        # in a temporary local interval, preserving DEAD across image spans.
        if self.token_map is None:
            raise ValueError("Engram requires a tokenizer or token_map")
        keep = min(chunk.start, self.config.engram_max_ngram_size - 1)
        history = chunk.state.engram_history[chunk.rows, :keep]
        offset = history.size(1)
        state = NgramHashState(
            self.token_map,
            self.engram_layout,
            ids.size(0),
            offset + ids.size(1),
        )
        state.cache[:, :offset] = history
        state.position, state.batch = offset, ids.size(0)
        hashes = state(ids, offset, mask)
        chunk.engram_history = state.cache
        return hashes

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        start_pos=0,
        images=None,
        token_types=None,
        *,
        image_mask=None,
        state=None,
    ):
        if (
            input_ids.ndim != 2
            or input_ids.device.type != "cpu"
            or self.device.type != "cpu"
        ):
            raise ValueError(
                "expected CPU token IDs [batch, sequence] and a CPU model"
            )
        initial = not torch.as_tensor(start_pos).any()
        if token_types is not None:
            if image_mask is not None:
                raise ValueError("supply either token_types or image_mask")
            image_mask = token_types >= 0
        if images is not None:
            if not initial or self.vision is None:
                raise ValueError(
                    "image spans require vision in the initial prefill"
                )
            if image_mask is None:
                image_mask = torch.zeros_like(input_ids, dtype=torch.bool)
                for row, sample in enumerate(images):
                    for img in sample or ():
                        image_mask[
                            row, img.start : img.start + img.types.numel()
                        ] = True
        if image_mask is not None and (
            image_mask.shape != input_ids.shape
            or image_mask.dtype != torch.bool
        ):
            raise ValueError("expected one boolean image mask per token")
        if state is None:
            if self.kv_state is None or (
                initial and not self.kv_state.verifying
            ):
                self.kv_state = self.new_state(input_ids.size(0))
            elif initial and any(self.kv_state.positions):
                raise RuntimeError("unresolved KV transaction")
            state = self.kv_state
        if state.config != self.config:
            raise ValueError("cache geometry differs from model")
        with state.stage_batch(input_ids, start_pos) as steps:
            results = [
                self._forward_chunk(
                    input_ids[step.rows],
                    images,
                    None if image_mask is None else image_mask[step.rows],
                    step,
                )
                for step in steps
            ]
            logits, taps = results[0]
            if len(results) > 1:
                logits = torch.cat([result[0] for result in results])
                taps = CapturedHiddenStates(
                    {
                        i: torch.cat([states[i] for _, states in results])
                        for i in taps
                    },
                    capture_spec=self.capture_spec,
                )
        return SpecVerifyResult(
            logits, taps, state if state.verifying else None
        )

    def _forward_chunk(self, input_ids, images, image_mask, chunk):
        mask = None if image_mask is None else ~image_mask
        hashes = (
            self._hashes(input_ids, mask, chunk) if self.engram_layout else None
        )
        h = self.embed(input_ids)
        if images is not None:
            merge_image_embeddings(
                images,
                h,
                encode_image=self.encode_image,
                image_start=self.image_start,
                image_end=self.image_end,
                image_newline=self.image_newline,
            )
        h = h.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1)
        pre = make_identity_pre_mix(h, self.config.hc_mult)
        taps = CapturedHiddenStates(capture_spec=self.capture_spec)
        for i, layer in enumerate(self.layers):
            if layer.engram is not None:
                h = layer.engram(h, hashes[:, :, layer.engram_index], mask)
            if i in self.config.dspark_target_layer_ids:
                taps[i] = h.mean(dim=2)
            h, pre = layer(h, pre, chunk, image_mask)
        logits = self.head(self.norm(hc_pre(h, pre)))
        return logits, taps
