"""HY4 Flash eager text decoder. Each returned cache belongs to one sequence."""

from copy import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..hy_v4.model import (
    HyV4HCHead, HyV4HCPre, HyV4MLA, HyV4MLP, HyV4MoEGate, HyV4RMSNorm,
    HyV4RotaryEmbedding, clamped_swiglu, hy4_hc_post, project_lm_head,
)
from ..hy_v4.serving_attn import project_mla_2d
from .compressed_indexer import CompressedIndexer, IndexState
from .engram import Engram
from .weight_map import DSA


@dataclass
class LayerCache:
    kv: torch.Tensor  # [retained positions, latent + rotary]
    index: IndexState | None


@dataclass
class SequenceCache:
    length: int
    history: torch.Tensor
    layers: tuple[LayerCache, ...]


class LatentMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, latent = config.hidden_size, config.routed_expert_hidden_size
        e, m = config.n_routed_experts, config.moe_intermediate_size
        self.limit = config.swiglu_limit
        self.gate = HyV4MoEGate(config)
        self.gate.weight = nn.Parameter(self.gate.weight.bfloat16())
        self.routed_expert_down_proj = nn.Linear(d, latent, bias=False, dtype=torch.bfloat16)
        self.routed_expert_up_proj = nn.Linear(latent, d, bias=False, dtype=torch.bfloat16)
        self.experts = nn.Module()
        self.experts.gate_up_proj = nn.Parameter(torch.empty(e, 2 * m, latent, dtype=torch.bfloat16))
        self.experts.down_proj = nn.Parameter(torch.empty(e, latent, m, dtype=torch.bfloat16))
        shared = copy(config)
        shared.intermediate_size = m * config.n_shared_experts
        self.shared_experts = HyV4MLP(shared).bfloat16()
        self.combine_output_norm = HyV4RMSNorm(d, config.rms_norm_eps).bfloat16()

    def forward(self, x):
        weights, selected = self.gate(x)
        latent = self.routed_expert_down_proj(x)
        combined = torch.zeros_like(latent, dtype=torch.float32)
        for expert in selected.unique().tolist():
            tokens, slots = (selected == expert).nonzero(as_tuple=True)
            gate, up = F.linear(latent[tokens], self.experts.gate_up_proj[expert]).chunk(2, -1)
            y = F.linear(clamped_swiglu(gate, up, self.limit), self.experts.down_proj[expert])
            combined.index_add_(0, tokens, y.float() * weights[tokens, slots, None])
        routed = self.routed_expert_up_proj(combined.to(x.dtype))
        return self.combine_output_norm(routed + self.shared_experts(x))


class FlashMLA(HyV4MLA):
    def __init__(self, config, layer):
        kind = config.layer_types[layer]
        geometry = copy(config)
        if kind == "sliding_attention":
            for attr in ("num_attention_heads", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"):
                setattr(geometry, attr, getattr(config, "swa_" + attr))
        super().__init__(geometry, layer)
        for module in self.children():
            module.bfloat16()
        self.window = config.sliding_window
        self.rotary_emb = HyV4RotaryEmbedding(self.qk_rope_head_dim, config.max_position_embeddings,
                                               config.rope_parameters[kind]["rope_theta"])
        self.post_proj_norm = HyV4RMSNorm(config.hidden_size, config.rms_norm_eps).bfloat16()
        self.compressed_indexer = CompressedIndexer(config) if kind == DSA else None

    def materialize_pool_segment(self, *, latent, slots):
        from batchgen.models.wrappers.attention import AttnWrapperBase
        pool = AttnWrapperBase.current_phase_state().prefill_pool
        if pool is None or slots.numel() != latent.shape[0]:
            raise ValueError("Invalid Flash prefix materialization")
        cache = pool.k[self.layer_idx]
        width = cache.size(-1)
        if latent.dtype != cache.dtype or latent.numel() != slots.numel() * width:
            raise ValueError("Flash prefix layout disagrees with MLA pool")
        cache.view(-1, width).index_copy_(0, slots.long(), latent.reshape(-1, width))
        return len(slots)

    def forward(self, x, positions, start, cache):
        cos, sin = self.rotary_emb(positions)
        qc, q_nope, q_rope, kv = project_mla_2d(self, x, cos, sin)
        first = start
        if cache is not None:
            first -= len(cache.kv)
            kv = torch.cat((cache.kv, kv))
        index = None
        if self.compressed_indexer is not None:
            indices, index = self.compressed_indexer(x, qc, cache.index if cache else None)
            retained = kv
        else:
            offsets = torch.arange(min(self.window, len(kv)), device=x.device)
            indices = positions[:, None] - offsets - first
            retained = kv[-self.window:].clone()
        out = self.attend_selected(x, q_nope, q_rope, kv, indices)
        return self.post_proj_norm(out), LayerCache(retained, index)

    def attend_selected(self, x, q_nope, q_rope, kv, indices):
        """Absorb kv_b into Q/output so the gathered history has a single KV head."""
        rank = self.config.kv_lora_rank
        w = self.kv_b_proj.weight.view(self.num_heads, -1, rank)
        wk, wv = w.split((self.qk_nope_head_dim, self.v_head_dim), 1)
        absorbed = torch.einsum("thd,hdr->thr", q_nope, wk)
        queries = torch.cat((absorbed, q_rope), -1)
        sink = self.learnable_sink_param[:, None]
        # Bound temporary storage to one selected history, even for long prefill.
        contexts = []
        for q, row in zip(queries, indices):
            selected = kv[row.long().clamp_min(0)].float()
            scores = (q.float() @ selected.T) * self.softmax_scale
            scores = scores.masked_fill(row < 0, -torch.inf)
            probs = torch.cat((scores, sink), -1).softmax(-1)[:, :-1]
            contexts.append((probs @ selected[:, :rank]).to(x.dtype))
        values = torch.einsum("thr,hvr->thv", torch.stack(contexts), wv).flatten(1)
        gated = values.float() * self.linear_gate(x).float().sigmoid()
        return self.o_proj(gated.to(x.dtype))


class DecoderLayer(nn.Module):
    def __init__(self, config, layer):
        super().__init__()
        self.engram_layer = (Engram(config, layer + 1).bfloat16()
                             if layer + 1 in config.engram["layer_ids"] else None)
        self.self_attn = FlashMLA(config, layer)
        self.hc_attn_layer = HyV4HCPre(config)
        self.hc_mlp_layer = HyV4HCPre(config)
        self.input_layernorm = HyV4RMSNorm(config.hidden_size, config.rms_norm_eps).bfloat16()
        self.post_attention_layernorm = HyV4RMSNorm(config.hidden_size, config.rms_norm_eps).bfloat16()
        self.dense = layer < config.first_k_dense_replace
        if self.dense:
            self.mlp = HyV4MLP(config).bfloat16()
            self.mlp.post_fc2_norm = HyV4RMSNorm(config.hidden_size, config.rms_norm_eps).bfloat16()
        else:
            self.mlp = LatentMoE(config)

    def forward(self, carrier, ids, history, positions, start, cache):
        if self.engram_layer is not None:
            carrier = self.engram_layer(carrier, ids, history)
        x, gate = self.hc_attn_layer(carrier)
        y, cache = self.self_attn(self.input_layernorm(x), positions, start, cache)
        carrier = hy4_hc_post(y, carrier, gate)
        x, gate = self.hc_mlp_layer(carrier)
        y = self.mlp(self.post_attention_layernorm(x))
        if self.dense:
            y = self.mlp.post_fc2_norm(y)
        return hy4_hc_post(y, carrier, gate), cache


class HyV4FlashForCausalLM(nn.Module):
    """Forward one sequence, or a rectangular batch of independent fresh sequences.

    Pass use_cache=True for (logits, SequenceCache), then supply cache on the next chunk.
    """

    def __init__(self, config):
        super().__init__()
        config.validate()
        if not (config.enable_ihc and config.sandwich_norm and config.gated_mla
                and config.learnable_sink and config.hc_mult == 4):
            raise ValueError("HY4 Flash requires four-stream iHC, sandwich norm, gated MLA and sink")
        if config.window_size is not None and list(config.window_size) != [config.sliding_window - 1, 0]:
            raise ValueError("SWA window_size disagrees with sliding_window")
        if set(config.indexer_types) != {"full"}:
            raise ValueError("HY4 Flash requires a full compressed index on each DSA layer")
        if config.gating_type != "elementwise" or config.tie_word_embeddings:
            raise ValueError("HY4 Flash requires an elementwise attention gate and an untied head")
        for kind in set(config.layer_types):
            if config.rope_parameters[kind]["rope_type"] != "default":
                raise ValueError(f"Unsupported HY4 Flash rope parameters for {kind}")
        self.config = config
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, dtype=torch.bfloat16)
        self.model.layers = nn.ModuleList(DecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.model.hc_head = HyV4HCHead(config)
        self.model.norm = HyV4RMSNorm(config.hidden_size, config.rms_norm_eps).bfloat16()
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, dtype=torch.bfloat16)

    def forward(self, input_ids, *, inputs_embeds=None, cache=None, use_cache=False):
        if inputs_embeds is not None and (inputs_embeds.shape != (*input_ids.shape, self.config.hidden_size)
                                          or inputs_embeds.dtype != torch.bfloat16):
            raise ValueError("inputs_embeds must contain one BF16 embedding per raw token ID")
        if input_ids.ndim == 2:
            if use_cache or cache is not None:
                raise ValueError("Pass a single 1-D sequence when using a SequenceCache")
            return torch.stack([self(row, inputs_embeds=None if inputs_embeds is None else inputs_embeds[i])
                                for i, row in enumerate(input_ids)])
        if input_ids.ndim != 1 or input_ids.numel() == 0:
            raise ValueError("Expected a nonempty token sequence")
        start = cache.length if cache else 0
        history = cache.history if cache else input_ids[:0]
        pos = torch.arange(start, start + len(input_ids), device=input_ids.device)
        embedded = self.model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        carrier = embedded[:, None].expand(-1, self.config.hc_mult, -1)
        states = []
        for i, layer in enumerate(self.model.layers):
            carrier, state = layer(carrier, input_ids, history, pos, start, cache.layers[i] if cache else None)
            states.append(state)
        hidden = self.model.norm(self.model.hc_head(carrier))
        logits = project_lm_head(self.lm_head, hidden, enable_fp32=True)
        if use_cache:
            history = torch.cat((history, input_ids))[-2:].clone()
            return logits, SequenceCache(start + len(input_ids), history, tuple(states))
        return logits
