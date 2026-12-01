"""HY4 A49B wrapper draft for the eager text reference.

The worker phase and weight keys follow the shared wrapper bases (C1, K15).
For resident weights, load the eager model with ``weights.load_eager_state``
first. On full indexer layers, bind its deferred indexer tensors to a
``HyV4IndexerProjections`` and attach it to the loaded attention module.
Streamed weights use the core engine's module-key leases. Paged KV and
grouped expert execution still need serving implementations.
"""

from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.models.hy.hy_v4.model import (
    HyV4HCPre,
    HyV4IndexerProjections,
    HyV4IndexerSelection,
    HyV4MLA,
    HyV4MoE,
    clamped_swiglu,
    hy4_layer_body,
    indexer_scores,
)
from batchgen.models.wrappers import AttnWrapperBase, ExpertWrapperBase

HY4_IHC_TRITON_TODO = "triton iHC kernels are pending the HY4 kernel plan"

_EXPERT_WEIGHT_NAMES = ("gate_proj.weight", "up_proj.weight", "down_proj.weight")


def _validate_reference_config(config: HyV4Config) -> None:
    if config.model_type != "hy_v4_vl":
        raise ValueError(f"HyV4 wrapper: unsupported model_type={config.model_type!r}")
    if not config.enable_ihc:
        raise ValueError("HyV4 wrapper requires enable_ihc=True")
    if config.hc_mult != 4:
        raise ValueError(f"HyV4 wrapper requires hc_mult=4, got {config.hc_mult!r}")
    if config.quantization == "fp8":
        raise NotImplementedError("HyV4 wrapper quantization='fp8' is not implemented")
    if config.quantization != "bf16":
        raise ValueError(f"HyV4 wrapper: unsupported quantization={config.quantization!r}")
    if config.phase not in (None, "prefill", "decode"):
        raise ValueError(f"HyV4 wrapper: unsupported phase={config.phase!r}")


def _validate_weight_source(core_engine, persistent: bool) -> None:
    if not persistent and not all(
        callable(getattr(core_engine, method, None))
        for method in ("get_weights", "free_weights_buffer_async")
    ):
        raise ValueError(
            "HyV4 streamed weights require core_engine.get_weights and "
            "core_engine.free_weights_buffer_async"
        )


class HyV4AttnWrapper(AttnWrapperBase):
    """Worker-shaped attention entry points for single-sequence eager parity."""

    def __init__(
        self,
        module: HyV4MLA,
        layer_idx: int,
        core_engine,
        engine_config,
        model_config: HyV4Config,
        persistent: bool = True,
        weight_dequant_scale: Optional[Dict[str, torch.Tensor]] = None,
        *,
        ihc_backend: str = "eager",
    ):
        _validate_reference_config(model_config)
        if ihc_backend == "triton":
            raise NotImplementedError(
                f"HyV4 iHC triton backend is not implemented: {HY4_IHC_TRITON_TODO}"
            )
        if ihc_backend != "eager":
            raise ValueError(f"HyV4 wrapper: unsupported ihc_backend={ihc_backend!r}")
        if model_config._attn_implementation != "eager":
            raise NotImplementedError(
                "HyV4 attention backend "
                f"_attn_implementation={model_config._attn_implementation!r} "
                "is not implemented"
            )
        for name, expected in (
            ("attention_type", "mla"),
            ("gated_mla", True),
            ("gating_type", "elementwise"),
            ("learnable_sink", True),
            ("mrope_interleaved", True),
            ("rope_type", "default"),
        ):
            actual = getattr(model_config, name)
            if actual != expected:
                raise ValueError(f"HyV4 attention requires {name}={expected!r}, got {actual!r}")
        model_config.validate()
        rope_dim = model_config.qk_rope_head_dim
        if not 0 < rope_dim <= model_config.index_head_dim or rope_dim % 2:
            raise ValueError("HyV4 qk_rope_head_dim must be positive, even and <= index_head_dim")
        if not 0 <= layer_idx < model_config.num_hidden_layers:
            raise ValueError(f"HyV4 attention: invalid layer_idx={layer_idx!r}")
        if weight_dequant_scale:
            raise NotImplementedError("HyV4 attention weight_dequant_scale is not implemented")
        _validate_weight_source(core_engine, persistent)
        if not isinstance(module, HyV4MLA) or module.rotary_emb is None:
            raise ValueError("HyV4 attention requires a HyV4MLA module with rotary_emb bound")
        indexer = getattr(module, "indexer", None)
        indexer_type = model_config.indexer_types[layer_idx]
        if indexer_type == "full" and not isinstance(indexer, HyV4IndexerProjections):
            raise ValueError("HyV4 indexer_types='full' requires bound HyV4IndexerProjections")
        if indexer_type == "shared" and indexer is not None:
            raise ValueError("HyV4 indexer_types='shared' requires no local indexer")
        super().__init__(module, layer_idx, core_engine, engine_config, model_config,
                         persistent, weight_dequant_scale)
        # Follow GLM-5's skeleton split. The norms and indexer stay resident.
        self._streamed_names = frozenset(
            name for name, _ in module.named_parameters()
            if not name.startswith("indexer.")
            and name not in ("q_a_layernorm.weight", "kv_a_layernorm.weight")
        )

    def project_indexer(
        self, hidden_states: torch.Tensor, position_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project the normalized query latent and rotate the indexer tails."""
        indexer = getattr(self.module, "indexer", None)
        if indexer is None:
            raise ValueError("HyV4 indexer_types='shared' has no local projections")
        cos, sin = self.module.rotary_emb(position_ids)
        q_latent = self.module.q_a_layernorm(self.module.q_a_proj(hidden_states))
        return indexer(q_latent, hidden_states, cos, sin)

    def _forward_eager(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        *,
        decode: bool,
        indexer_selection: Optional[HyV4IndexerSelection],
    ) -> Tuple[torch.Tensor, None, None]:
        tokens = hidden_states.size(1)
        if position_ids is None:
            position_ids = torch.arange(tokens, device=hidden_states.device)
        else:
            position_ids = position_ids.reshape(-1)
            if position_ids.numel() != tokens:
                raise ValueError("HyV4 eager position_ids must cover the complete context")
        causal = torch.ones((tokens, tokens), device=hidden_states.device,
                            dtype=torch.bool).tril_()
        if attention_mask is None:
            attention_mask = hidden_states.new_zeros(())
        if attention_mask.ndim > 4 or any(size != 1 for size in attention_mask.shape[:-2]):
            raise ValueError("HyV4 eager attention requires a mask shared by all heads")
        attention_mask = attention_mask.reshape(attention_mask.shape[-2:])
        if not attention_mask.is_floating_point():
            causal = causal & attention_mask.bool()
            attention_mask = hidden_states.new_zeros(())
        attention_mask = attention_mask.broadcast_to(causal.shape).masked_fill(~causal, -torch.inf)

        start = tokens - 1 if decode else 0
        full = self.model_config.indexer_types[self.layer_idx] == "full"
        if full:
            q, k, head_weights = self.project_indexer(hidden_states[0], position_ids)
            indices = indexer_scores(
                q[start:], k, head_weights[start:],
                valid_keys=~attention_mask[start:].isneginf(),
                topk=self.model_config.index_topk,
            )
        else:
            if indexer_selection is None or indexer_selection.indices is None:
                raise ValueError("HyV4 shared indexer requires the preceding full layer's selection")
            indices = indexer_selection.indices
            if indices.shape != (tokens - start, self.model_config.index_topk):
                raise ValueError("HyV4 shared indexer selection does not match the query rows")

        # Scatter into a spare column for -1 so padding never re-enables key 0.
        selected = torch.zeros((tokens - start, tokens + 1), device=hidden_states.device,
                               dtype=torch.bool)
        columns = indices.masked_fill(indices == -1, tokens).long()
        selected.scatter_(1, columns, True)
        attention_mask[start:].masked_fill_(~selected[:, :tokens], -torch.inf)
        # Eager MLA appends the sink before softmax and gates the heads before o_proj.
        output, _, _ = self.module(hidden_states, attention_mask=attention_mask,
                                   position_ids=position_ids)
        if full and indexer_selection is not None:
            indexer_selection.indices = indices
        return (output[:, -1:] if decode else output), None, None

    def _forward_prefill(
        self, hidden_states: torch.Tensor, *, attention_mask=None, position_ids=None,
        indexer_selection=None,
    ) -> Tuple[torch.Tensor, None, None]:
        return self._forward_eager(
            hidden_states, attention_mask, position_ids, decode=False,
            indexer_selection=indexer_selection,
        )

    def _forward_decode(
        self, hidden_states: torch.Tensor, *, past_hidden_states=None,
        attention_mask=None, position_ids=None,
        indexer_selection=None,
    ) -> Tuple[torch.Tensor, None, None]:
        # The replay takes the previous normalized per-layer attention inputs.
        if hidden_states.size(1) != 1 or past_hidden_states is None:
            raise ValueError(
                "HyV4 eager decode requires one new token and explicit past_hidden_states"
            )
        context = torch.cat([past_hidden_states, hidden_states], dim=1)
        return self._forward_eager(
            context, attention_mask, position_ids, decode=True,
            indexer_selection=indexer_selection,
        )

    def require_eager_layout(self):
        if self.prepack_mode:
            raise NotImplementedError("HyV4 packed prefill is not implemented")
        if self.phase == "decode" and self.gpu_paged_kv_manager is not None:
            raise NotImplementedError("HyV4 paged KV decode is not implemented")

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, None, None]:
        self.require_eager_layout()
        if self.phase == "prefill":
            phase_forward = self._forward_prefill
        elif self.phase == "decode":
            phase_forward = self._forward_decode
        else:
            raise ValueError(f"HyV4 attention: unsupported phase={self.phase!r}")
        if hidden_states.ndim != 3 or hidden_states.size(0) != 1 or hidden_states.size(1) == 0:
            raise ValueError("HyV4 eager attention requires hidden_states shaped [1, tokens, hidden]")
        if self.persistent:
            return phase_forward(hidden_states, **kwargs)

        weights = self.load_weights(self.module_key)
        original = {}
        try:
            if weights.keys() != self._streamed_names:
                raise ValueError(f"HyV4 streamed {self.module_key} weights must provide "
                                 f"exactly {sorted(self._streamed_names)}")
            original = {name: self.module.get_parameter(name).data for name in weights}
            self.apply_weights(weights)
            return phase_forward(hidden_states, **kwargs)
        finally:
            for name, tensor in original.items():
                self.module.get_parameter(name).data = tensor
            self._applied_param_keys = None
            # The eager ops above enqueue their last reads on the current
            # stream, which the core uses to record its release event.
            self.core_engine.free_weights_buffer_async(self.module_key)

    @torch.no_grad()
    def forward_layer(
        self,
        hidden_states: torch.Tensor,
        *,
        hc_attn_pre: HyV4HCPre,
        hc_mlp_pre: HyV4HCPre,
        input_layernorm: nn.Module,
        post_attention_layernorm: nn.Module,
        mlp_fn: Callable[[torch.Tensor], torch.Tensor],
        **attention_kwargs,
    ) -> torch.Tensor:
        """Carry [tokens, 4, hidden] through iHC around both sub-blocks."""
        cfg = self.model_config
        if hidden_states.ndim == 3 and hidden_states.shape[1:] != (cfg.hc_mult, cfg.hidden_size):
            raise ValueError("HyV4 iHC residual must be shaped [tokens, hc_mult, hidden_size]")

        def attn_fn(reduced: torch.Tensor) -> torch.Tensor:
            output, _, _ = self(hidden_states=reduced.unsqueeze(0), **attention_kwargs)
            return output.squeeze(0)

        return hy4_layer_body(
            hidden_states=hidden_states,
            hc_attn_pre=hc_attn_pre,
            hc_mlp_pre=hc_mlp_pre,
            input_layernorm=input_layernorm,
            post_attention_layernorm=post_attention_layernorm,
            attn_fn=attn_fn,
            mlp_fn=mlp_fn,
            hc_mult=cfg.hc_mult,
            hidden_size=cfg.hidden_size,
        )


class HyV4ExpertWrapper(ExpertWrapperBase):
    """Single-expert eager reference for a routed or shared expert (C3)."""

    def __init__(
        self,
        module: Optional[HyV4MoE],
        layer_idx: int,
        expert_idx: int,
        core_engine,
        engine_config,
        model_config: HyV4Config,
        persistent: bool = False,
        weight_dequant_scale: Optional[Dict[str, torch.Tensor]] = None,
        is_fp8: bool = False,
    ):
        _validate_reference_config(model_config)
        if model_config.hidden_act != "silu":
            raise ValueError(f"HyV4 expert: unsupported hidden_act={model_config.hidden_act!r}")
        if not model_config.first_k_dense_replace <= layer_idx < model_config.num_hidden_layers:
            raise ValueError(f"HyV4 expert requires an MoE layer, got layer_idx={layer_idx!r}")
        if not -1 <= expert_idx < model_config.n_routed_experts:
            raise ValueError(f"HyV4 expert: invalid expert_idx={expert_idx!r}")
        if expert_idx == -1 and model_config.n_shared_experts <= 0:
            raise ValueError("HyV4 expert_idx=-1 requires n_shared_experts > 0")
        if expert_idx >= 0 and not (model_config.swiglu_limit and model_config.swiglu_limit > 0):
            raise ValueError("HyV4 routed expert requires swiglu_limit > 0")
        if is_fp8 or weight_dequant_scale:
            raise NotImplementedError("HyV4 expert is_fp8/weight_dequant_scale is not implemented")
        _validate_weight_source(core_engine, persistent)
        if persistent and not isinstance(module, HyV4MoE):
            raise ValueError("HyV4 persistent expert requires a loaded HyV4MoE module")
        super().__init__(module, layer_idx, expert_idx, core_engine, engine_config,
                         model_config, persistent)

    def _resident_weights(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        moe = self.module
        if self.expert_idx == -1:
            return (moe.shared_gate_proj.weight, moe.shared_up_proj.weight,
                    moe.shared_down_proj.weight)
        gate, up = moe.experts_gate_up[self.expert_idx].chunk(2, dim=0)
        return gate, up, moe.experts_down[self.expert_idx]

    def _forward_impl(self, hidden_states, gate_weight, up_weight, down_weight):
        gate = F.linear(hidden_states, gate_weight)
        up = F.linear(hidden_states, up_weight)
        if self.expert_idx == -1:
            activated = F.silu(gate) * up
        else:
            activated = clamped_swiglu(gate, up, self.model_config.swiglu_limit)
        return F.linear(activated, down_weight)

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor, out=None, x_fp8=None, x_scale=None) -> torch.Tensor:
        if out is not None or x_fp8 is not None or x_scale is not None:
            raise ValueError("HyV4 eager expert does not support out, x_fp8 or x_scale")
        if self.persistent:
            return self._forward_impl(hidden_states, *self._resident_weights())

        weights = self.load_weights(self.module_key)
        try:
            return self._forward_impl(hidden_states, *(weights[name] for name in _EXPERT_WEIGHT_NAMES))
        finally:
            # All three projections consume the lease on the current stream.
            self.core_engine.free_weights_buffer_async(self.module_key)
