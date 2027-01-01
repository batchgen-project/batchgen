"""Native next-token heads and HY4's built-in block drafter.

Native decoder execution and target KV selection are injected model seams. They
preserve model-specific MLA/MoE and sparse index semantics without importing a
model runtime. DFly linears retain the released checkpoint names.
"""

import logging
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from batchgen.contracts.spec_algorithm import SpecCapability, SpecDraftPlan
from batchgen.speculative.accept import assert_valid_logits
from batchgen.speculative.algorithms.common import (
    AlgorithmBase,
    AutoregressiveAlgorithm,
    GatedMLP,
    RMSNorm,
    Rotary,
    absorbed_mla,
    checkpoint_state,
    preserve_module_shapes,
    strict_load,
    validate_dimensions,
)

MODULE_CONTRACT = {
    "purpose": "Execute native MTP fusion and HY4 DFly with injected native decoder and target KV references.",
    "state_lifetime": "round",
    "owned_mutable_state": (
        "NativeMtpHead.decoder",
        "TargetMtpHead.native_head",
        "HyV4DflyHead.layers",
        "HyV4DflyHead.mtp_fusion",
        "HyV4DflyHead.hidden_correction",
        "HyV4DflyAlgorithm._confidence",
    ),
    "allowed_collaborators": (
        "batchgen.contracts.spec_algorithm",
        "batchgen.ops.attention.mla.sparse_dispatch",
        "batchgen.ops.gemm.w8a8",
        "batchgen.ops.quantization.act_quant",
        "batchgen.speculative.accept",
        "batchgen.speculative.algorithms.common",
    ),
}


@dataclass(frozen=True, kw_only=True)
class NativeMtpConfig:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    hidden_state_layers: tuple[int, ...] = (77,)
    max_draft_k: int = 1
    mtp_layer_idx: int = 78
    has_draft_kv: bool = True
    draft_kv_layers: int = 1
    index_share_for_mtp_iteration: bool = True
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_scaling_factor: float = 1.0

    def __post_init__(self):
        validate_dimensions(self)
        if len(self.hidden_state_layers) != 1:
            raise ValueError("native MTP consumes one previous hidden state")
        if (
            type(self.max_draft_k) is not int
            or self.max_draft_k < 1
            or self.vocab_size < 1
        ):
            raise ValueError("invalid MTP draft depth or vocabulary")
        if self.draft_kv_layers != (1 if self.has_draft_kv else 0):
            raise ValueError("a native MTP decoder owns zero or one KV layer")
        if type(self.mtp_layer_idx) is not int or self.mtp_layer_idx < 0:
            raise ValueError("invalid native MTP layer index")
        if type(self.index_share_for_mtp_iteration) is not bool:
            raise ValueError("index sharing must be explicit boolean metadata")


class NativeMtpHead(nn.Module):
    """Decoder returns (hidden, k, v), with padded KV [B,T,N,D].

    Its forward signature is (hidden, positions, *, context, metadata). Metadata
    carries the immutable view, the native layer index and index-sharing flag.
    This explicit seam is required: a dense generic block cannot load a native
    MLA/MoE checkpoint correctly. The supplied module stays shared by reference.
    """

    @preserve_module_shapes()
    def __init__(self, cfg, decoder):
        super().__init__()
        self.cfg = cfg
        self.enorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.hnorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.eh_proj = nn.Linear(
            2 * cfg.hidden_size, cfg.hidden_size, bias=False
        )
        self.decoder = decoder
        self.shared_head = nn.Module()
        self.shared_head.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def fuse(self, taps):
        return taps[self.cfg.hidden_state_layers[0]]

    def step(self, hidden, embedded, positions, *, context=None, metadata=None):
        fused = self.eh_proj(
            torch.cat((self.enorm(embedded), self.hnorm(hidden)), dim=-1)
        )
        return self.decoder(
            fused, positions, context=context, metadata=metadata
        )

    def greedy_project(self, hidden, target_lm_head):
        logits = self.project(hidden, target_lm_head)
        if logits.shape[-1] != self.cfg.vocab_size:
            raise ValueError("target lm_head must return the complete global vocabulary")
        assert_valid_logits(logits)
        return logits.argmax(-1)

    def project(self, hidden, target_lm_head):
        return target_lm_head(self.shared_head.norm(hidden))

    def forward(
        self,
        hidden,
        token_ids,
        positions,
        *,
        target_embed_tokens,
        target_lm_head,
        context=None,
        metadata=None,
    ):
        hidden, k, v = self.step(
            hidden,
            target_embed_tokens(token_ids),
            positions,
            context=context,
            metadata=metadata,
        )
        return self.project(hidden, target_lm_head), hidden, k, v


class NativeMtpAlgorithm(AutoregressiveAlgorithm):
    name = "mtp"
    config_type = NativeMtpConfig

    @property
    def capability(self):
        cfg = self.cfg
        return SpecCapability(
            prefill_history_mode="hidden_and_token_history",
            max_draft_k=cfg.max_draft_k,
            requires_hidden_states=True,
            hidden_state_layers=cfg.hidden_state_layers,
            uses_target_embedded_weights=True,
            requires_target_embed_ref=True,
            requires_target_lm_head_ref=True,
            has_draft_kv=cfg.has_draft_kv,
            draft_kv_layers=cfg.draft_kv_layers,
        )

    def _metadata(self, view):
        return {
            "view": view,
            "mtp_layer_idx": self.cfg.mtp_layer_idx,
            "index_share_for_mtp_iteration": self.cfg.index_share_for_mtp_iteration,
        }

    def load(self, engine, draft_path=None, cfg=None):
        supplied = self._configure(engine, cfg)
        decoder = getattr(engine, "mtp_decoder", None)
        native_head = getattr(engine, "mtp_head", None)
        if decoder is None and native_head is not None:
            if supplied is not None or draft_path is not None:
                raise ValueError("target MTP weights are already loaded; do not supply another checkpoint")
            if not callable(getattr(engine, "mtp_context_provider", None)):
                raise ValueError("target MTP head requires an mtp_context_provider")
            if not isinstance(native_head, nn.Module):
                raise TypeError("target MTP head must be a module")
            if getattr(native_head, "layer_idx", None) != self.cfg.mtp_layer_idx:
                raise ValueError("target MTP head layer differs from the draft configuration")
            if getattr(native_head, "index_share_for_mtp_iteration", None) is not True:
                raise ValueError("target MTP head requires index_share_for_mtp_iteration=True")
            self.head = TargetMtpHead(self.cfg, native_head, engine.mtp_context_provider)
            self._loaded = True
            return
        if not isinstance(decoder, nn.Module):
            raise TypeError(
                "native MTP requires an injected mtp_decoder module"
            )
        if any(
            p.device != self.device
            or p.dtype not in (torch.bfloat16, torch.float32)
            for p in decoder.parameters()
        ):
            raise ValueError("native decoder placement must match the engine")
        head = NativeMtpHead(self.cfg, decoder)
        # Move only owned fusion/norms, never convert the borrowed decoder.
        for module in (head.enorm, head.hnorm, head.eh_proj, head.shared_head):
            module.to(device=self.device, dtype=self.dtype)
        if supplied is None and draft_path is None:
            supplied = engine.mtp_state_dict
        state = checkpoint_state(draft_path, supplied)
        prefix = f"model.layers.{self.cfg.mtp_layer_idx}."
        if state and all(key.startswith(prefix) for key in state):
            state = {key[len(prefix) :]: value for key, value in state.items()}
            state = {
                key
                if key.startswith(
                    ("enorm.", "hnorm.", "eh_proj.", "shared_head.")
                )
                else "decoder." + key: value
                for key, value in state.items()
            }
        strict_load(head, state)
        self.head = head
        self._loaded = True


class TargetMtpHead(nn.Module):
    """Borrow the complete target head, including its fusion and final norm.

    The model-specific context provider receives private committed draft KV
    and returns (verify_context, read_kv). read_kv yields this call's K/V in
    [B,T,N,D], after the native MLA/MoE head has run. The algorithm owns its
    append/rollback lifecycle. The provider binds the target's logical top-k
    with index sharing; it may not substitute a dense generic decoder.
    """

    def __init__(self, cfg, native_head, context_provider):
        super().__init__()
        self.cfg = cfg
        self.native_head = native_head
        self.context_provider = context_provider

    def fuse(self, taps):
        return taps[self.cfg.hidden_state_layers[0]]

    def step(self, hidden, embedded, positions, *, context=None, metadata=None):
        verify_context, read_kv = self.context_provider(
            positions=positions, context=context, metadata=metadata,
        )
        if not callable(read_kv):
            raise TypeError("MTP context must provide a KV capture reader")
        output = self.native_head(embedded, hidden, verify_context=verify_context)
        k, v = read_kv()
        return output, k, v

    def greedy_project(self, hidden, target_lm_head):
        logits = self.project(hidden, target_lm_head)
        if logits.shape[-1] != self.cfg.vocab_size:
            raise ValueError("target lm_head must return the complete global vocabulary")
        assert_valid_logits(logits)
        return logits.argmax(-1)

    def project(self, hidden, target_lm_head):
        # Native head already applied shared_head.norm exactly once.
        return target_lm_head(hidden)


@dataclass(frozen=True, kw_only=True)
class HyV4DflyConfig:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    hidden_state_layers: tuple[int, ...] = (77,)
    dfly_num_hidden_layers: int = 5
    dfly_block_size: int = 5
    dfly_enable_ihc: bool = False
    dfly_mlp_type: str = "dense"
    hc_mult: int = 4
    dfly_target_kv_layers: tuple[int, ...] = (61, 65, 69, 73, 77)
    dfly_target_index_layer: tuple[int, ...] = (61, 65, 69, 73, 77)
    dfly_target_index_topk: int | None = None
    dfly_post_proj_norm: bool = False
    dfly_quantization: str | None = None
    dfly_mask_token_id: int = 0
    dfly_attn_causal: bool = True
    dfly_enable_hidden_correction: bool = True
    dfly_mtp_fusion: str = "slot0"
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    hidden_correction_intermediate_size: int = 6144
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000000.0

    def __post_init__(self):
        validate_dimensions(self)
        if len(self.hidden_state_layers) != 1:
            raise ValueError("DFly slot0 fusion requires one final hidden tap")
        for name in (
            "dfly_num_hidden_layers",
            "q_lora_rank",
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
            "hidden_correction_intermediate_size",
            "hc_mult",
            "vocab_size",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if (
            self.qk_rope_head_dim % 2
            or type(self.dfly_block_size) is not int
            or self.dfly_block_size < 2
        ):
            raise ValueError("invalid rotary dimension or DFly block size")
        for name in ("dfly_target_kv_layers", "dfly_target_index_layer"):
            layers = getattr(self, name)
            if (
                not isinstance(layers, tuple)
                or len(layers) != self.dfly_num_hidden_layers
                or any(type(i) is not int or i < 0 for i in layers)
            ):
                raise ValueError(
                    f"{name} must identify one target layer per draft layer"
                )
        if type(self.rope_theta) not in (float, int) or not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            raise ValueError("invalid DFly rope_theta")
        for name in ("dfly_post_proj_norm", "dfly_enable_hidden_correction", "dfly_attn_causal", "dfly_enable_ihc"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if self.dfly_quantization not in (None, "bf16", "fp8"):
            raise ValueError("unsupported DFly quantization")
        if self.dfly_target_index_topk is not None and (
            type(self.dfly_target_index_topk) is not int or self.dfly_target_index_topk < 1
        ):
            raise ValueError("dfly_target_index_topk must be positive")
        if type(self.dfly_mask_token_id) is not int or not 0 <= self.dfly_mask_token_id < self.vocab_size:
            raise ValueError("DFly mask token outside vocabulary")
        if self.dfly_mtp_fusion != "slot0":
            raise ValueError("only slot0 DFly fusion is implemented")
        if self.dfly_mlp_type != "dense":
            raise ValueError(f"unsupported DFly MLP type: {self.dfly_mlp_type!r}")


@dataclass(frozen=True)
class DflyTargetKV:
    """Read-only target MLA context after sparse selection, including RoPE.

    latent [B,C,R] is normalized target KV latent; rope [B,C,Drope] is already
    rotated. mask [B,W,C] describes the exact visible context per query. The
    provider, not the algorithm, implements target index sharing/top-k selection.
    """

    latent: torch.Tensor
    rope: torch.Tensor
    mask: torch.Tensor


@dataclass(frozen=True)
class DflyPagedTargetKV:
    """Lazy paged target MLA context with left-compacted physical slots.

    Avoids materializing five layer-distinct BF16 KV copies per proposal: each
    draft layer reads its own ``kv_cache`` / ``slots`` sequentially using a
    single shared scratch workspace.
    """

    kv_cache: torch.Tensor
    slots: torch.Tensor
    valid_lengths: torch.Tensor
    packed_fp8: bool
    workspace: torch.Tensor | None = None


class DflyRMSNorm(RMSNorm):
    """HY native norm: FP32 normalization/scale, then activation-dtype output."""

    def forward(self, x):
        values = x.float()
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * normalized).to(x.dtype)


def _block_fp8_ops():
    from batchgen.ops.gemm.w8a8 import w8a8_gemm
    from batchgen.ops.quantization.act_quant import act_quant
    return act_quant, w8a8_gemm


class DflyBlockFP8Linear(nn.Module):
    """Keep checkpoint blocks intact and quantize each activation row along K."""

    def __init__(self, linear):
        super().__init__()
        n, k = linear.weight.shape
        self.register_buffer("weight", linear.weight.new_empty((n, k), dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_scale_inv", linear.weight.new_empty(
            ((n + 127) // 128, (k + 127) // 128), dtype=torch.bfloat16))

    def forward(self, x):
        rows = x.reshape(-1, self.weight.shape[1]).contiguous()
        quantized, scales = self.quantize(rows, block_size=128, use_ue8m0=False)
        result = self.gemm(quantized, scales, self.weight, self.weight_scale_inv)
        return result.view(*x.shape[:-1], self.weight.shape[0])


class DflyMLA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        n = cfg.num_attention_heads
        qdim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
        self.q_a_proj = nn.Linear(cfg.hidden_size, cfg.q_lora_rank, bias=False)
        self.q_a_layernorm = DflyRMSNorm(cfg.q_lora_rank, cfg.rms_norm_eps)
        self.q_b_proj = nn.Linear(cfg.q_lora_rank, n * qdim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            cfg.hidden_size, cfg.kv_lora_rank + cfg.qk_rope_head_dim, bias=False
        )
        self.kv_a_layernorm = DflyRMSNorm(cfg.kv_lora_rank, cfg.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            cfg.kv_lora_rank,
            n * (cfg.qk_nope_head_dim + cfg.v_head_dim),
            bias=False,
        )
        self.linear_gate = nn.Linear(
            cfg.hidden_size, n * cfg.v_head_dim, bias=False
        )
        self.o_proj = nn.Linear(n * cfg.v_head_dim, cfg.hidden_size, bias=False)
        post_norm = getattr(cfg, "dfly_post_proj_norm", getattr(cfg, "sandwich_norm", False))
        self.post_proj_norm = DflyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps) if post_norm else None
        self.learnable_sink_param = nn.Parameter(
            torch.zeros(n, dtype=torch.float32)
        )
        self.rotary = Rotary(
            cfg.qk_rope_head_dim, cfg.rope_theta, interleaved=True
        )
        local = torch.ones((cfg.dfly_block_size, cfg.dfly_block_size), dtype=torch.bool)
        self.register_buffer("_local_mask", local.tril() if cfg.dfly_attn_causal else local,
                             persistent=False)

    def forward(self, x, positions, context):
        cfg, b, width = self.cfg, x.shape[0], x.shape[1]
        if width > self._local_mask.shape[0]:
            # The standalone attention API also serves longer reference
            # blocks. Grow once; production proposals fit the loaded buffer.
            local = torch.ones((width, width), dtype=torch.bool, device=x.device)
            self._local_mask = local.tril() if cfg.dfly_attn_causal else local
        paged = isinstance(context, DflyPagedTargetKV)
        if not paged and not isinstance(context, DflyTargetKV):
            raise TypeError("DFly target KV provider must return DflyTargetKV")
        if paged:
            if (
                context.slots.ndim != 2
                or context.slots.shape[0] != b
                or context.valid_lengths.shape != (b,)
                or context.slots.device != x.device
                or context.valid_lengths.device != x.device
                or context.kv_cache.device != x.device
            ):
                raise ValueError("DFly paged target KV context shape/device mismatch")
        else:
            c = context.latent.shape[1]
            if (
                context.latent.shape != (b, c, cfg.kv_lora_rank)
                or context.rope.shape != (b, c, cfg.qk_rope_head_dim)
                or context.mask.shape != (b, width, c)
            ):
                raise ValueError("DFly target KV context shape mismatch")
            if (
                context.mask.dtype != torch.bool
                or any(
                    t.device != x.device
                    for t in (context.latent, context.rope, context.mask)
                )
                or any(t.dtype != x.dtype for t in (context.latent, context.rope))
            ):
                raise ValueError("DFly context dtype/device mismatch")
        assert self.kv_b_proj.bias is None, "absorbed MLA requires a bias-free KV projection"
        if b == 0 or width == 0:
            return x.new_empty((b, width, cfg.hidden_size))
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x))).reshape(
            b, width, cfg.num_attention_heads, cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
        )
        q_nope, q_rope = q.split(
            (cfg.qk_nope_head_dim, cfg.qk_rope_head_dim), dim=-1
        )
        q_rope = self.rotary(q_rope, positions)
        local_latent, local_rope = self.kv_a_proj_with_mqa(x).split(
            (cfg.kv_lora_rank, cfg.qk_rope_head_dim), dim=-1
        )
        local_latent = self.kv_a_layernorm(local_latent)
        local_rope = self.rotary(local_rope[:, :, None], positions).squeeze(2)
        weight = self.kv_b_proj.weight.reshape(
            cfg.num_attention_heads, cfg.qk_nope_head_dim + cfg.v_head_dim, cfg.kv_lora_rank)
        scale = (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) ** -0.5
        if paged:
            from batchgen.ops.attention.mla.sparse_dispatch import dfly_paged_target_mla

            w_uk, w_uv = weight.split((cfg.qk_nope_head_dim, cfg.v_head_dim), dim=1)
            q_abs = torch.einsum("bwhd,hdr->bwhr", q_nope, w_uk).contiguous()
            t_out, t_lse = dfly_paged_target_mla(
                q_rope.contiguous(),
                q_abs,
                context.kv_cache,
                context.slots,
                context.valid_lengths,
                scale,
                workspace=context.workspace,
                packed_fp8=context.packed_fp8,
            )
            s_loc = (
                torch.einsum("bwhr,bkr->bwhk", q_abs, local_latent)
                + torch.einsum("bwhd,bkd->bwhk", q_rope, local_rope)
            ).float() * scale
            s_loc = s_loc.masked_fill(
                ~self._local_mask[:width, :width][None, :, None, :], -torch.inf
            )
            sink = self.learnable_sink_param[None, None, :, None].float().expand(
                b, width, cfg.num_attention_heads, 1
            )
            all_probs = torch.softmax(
                torch.cat((t_lse.unsqueeze(-1), s_loc, sink), dim=-1), dim=-1
            )
            w_target = all_probs[..., 0:1]
            w_local = all_probs[..., 1:1 + width]
            ctx = w_target * t_out.float() + torch.einsum(
                "bwhk,bkr->bwhr", w_local.to(local_latent.dtype), local_latent
            ).float()
            output = torch.einsum("bwhr,hdr->bwhd", ctx.to(q_nope.dtype), w_uv).flatten(-2)
        else:
            latent = torch.cat((context.latent, local_latent), dim=1)
            rope = torch.cat((context.rope, local_rope), dim=1)
            local = self._local_mask[:width, :width].expand(b, width, width)
            mask = torch.cat((context.mask, local), dim=-1)
            output = absorbed_mla(
                q_nope, q_rope, latent, rope, weight, mask,
                scale=scale,
                sink=self.learnable_sink_param,
            )
        output = (
            output.float() * torch.sigmoid(self.linear_gate(x).float())
        ).to(x.dtype)
        output = self.o_proj(output)
        return self.post_proj_norm(output) if self.post_proj_norm is not None else output


class DflyDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = DflyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = DflyMLA(cfg)
        self.post_attention_layernorm = DflyRMSNorm(
            cfg.hidden_size, cfg.rms_norm_eps
        )
        self.mlp = GatedMLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, x, positions, context):
        x = x + self.self_attn(self.input_layernorm(x), positions, context)
        return x + self.mlp(self.post_attention_layernorm(x))


class DflyFusion(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.enorm = DflyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.hnorm = DflyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.eh_proj = nn.Linear(
            2 * cfg.hidden_size, cfg.hidden_size, bias=False
        )
        self.gate = nn.Parameter(torch.ones(cfg.hidden_size))

    def forward(self, embed, hidden):
        update = self.eh_proj(
            torch.cat((self.enorm(embed), self.hnorm(hidden)), dim=-1).to(self.eh_proj.weight.dtype)
        )
        return (embed.float() + self.gate.float() * update.float()).to(embed.dtype)


class DflyHiddenCorrection(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.hidden_norm = DflyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.embed_norm = DflyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.gate_proj = nn.Linear(
            2 * cfg.hidden_size,
            cfg.hidden_correction_intermediate_size,
            bias=False,
        )
        self.up_proj = nn.Linear(
            2 * cfg.hidden_size,
            cfg.hidden_correction_intermediate_size,
            bias=False,
        )
        self.down_proj = nn.Linear(
            cfg.hidden_correction_intermediate_size, cfg.hidden_size, bias=False
        )

    def forward(self, hidden, previous_embed):
        x = torch.cat(
            (self.hidden_norm(hidden), self.embed_norm(previous_embed)), dim=-1
        )
        return hidden + self.down_proj(
            F.silu(self.gate_proj(x)) * self.up_proj(x)
        )


class HyV4DflyHead(nn.Module):
    @preserve_module_shapes()
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("query_offsets", torch.arange(cfg.dfly_block_size), persistent=False)
        self.mtp_fusion = DflyFusion(cfg)
        self.hidden_correction = DflyHiddenCorrection(cfg)
        self.confidence_head = nn.Module()
        self.confidence_head.proj = nn.Linear(cfg.hidden_size, 1, bias=True)
        self.final_norm = DflyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.layers = nn.ModuleList(
            [DflyDecoder(cfg) for _ in range(cfg.dfly_num_hidden_layers)]
        )

    def forward(self, embeddings, target_hidden, positions, contexts):
        anchor = self.mtp_fusion(embeddings[:, :1], target_hidden)
        hidden = torch.cat((anchor, embeddings[:, 1:]), dim=1)
        for layer, context in zip(self.layers, contexts, strict=True):
            hidden = layer(hidden, positions, context)
        return self.final_norm(hidden)


class HyV4DflyAlgorithm(AlgorithmBase):
    name = "dfly"
    config_type = HyV4DflyConfig

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._confidence = None

    @property
    def capability(self):
        return self.capture_capability(self.cfg.dfly_block_size - 1, self.cfg.hidden_state_layers)

    @staticmethod
    def capture_capability(max_draft_k, layers):
        # Query-block KV is ephemeral; the provider owns authoritative target KV.
        return SpecCapability(
            prefill_history_mode="anchor_only",
            max_draft_k=max_draft_k,
            requires_hidden_states=True,
            hidden_state_layers=layers,
            uses_target_embedded_weights=True,
            requires_target_embed_ref=True,
            requires_target_lm_head_ref=True,
            fixed_verify_width=True,
        )

    def load(self, engine, draft_path=None, cfg=None):
        supplied = self._configure(engine, cfg)
        self.target_greedy_lm_head = getattr(engine, "target_greedy_lm_head", None)
        if self.target_greedy_lm_head is None:
            # Standalone reference engines can explicitly keep the full logits
            # contract; production HY4 supplies the sharded argmax callable.
            logging.getLogger(__name__).warning(
                "DFly target has no greedy lm_head callable; greedy proposals use full logits"
            )
            self.target_greedy_lm_head = self._greedy_from_logits
        elif not callable(self.target_greedy_lm_head):
            raise TypeError("target_greedy_lm_head must be callable")
        self.target_kv_provider = getattr(engine, "target_kv_provider", None)
        if not callable(self.target_kv_provider):
            raise TypeError(
                "DFly requires a target_kv_provider preserving target index selection"
            )
        self.target_hidden_reduce = getattr(
            engine, "target_hidden_reduce", None
        )
        if self.cfg.dfly_enable_ihc and not callable(self.target_hidden_reduce):
            raise TypeError(
                "iHC carrier requires the target's learned target_hidden_reduce callable"
            )
        head = HyV4DflyHead(self.cfg).to(device=self.device, dtype=self.dtype)
        if supplied is None and draft_path is None:
            supplied = engine.dfly_state_dict
        state = checkpoint_state(draft_path, supplied)
        prefix = "model.dfly_layers."
        if state and all(key.startswith(prefix) for key in state):
            state = {key[len(prefix) :]: value for key, value in state.items()}
            state = {
                "layers." + key
                if key.split(".", 1)[0].isdigit()
                else key: value
                for key, value in state.items()
            }
        # Standalone heads may infer precision from the checkpoint. A declared
        # release must match all six projections in every layer, including scales.
        precision = self.cfg.dfly_quantization
        if precision is None:
            precision = "fp8" if any(t.dtype == torch.float8_e4m3fn or k.endswith(".weight_scale_inv")
                                     for k, t in state.items()) else "bf16"
        projections = []
        if precision == "fp8":
            if self.dtype != torch.bfloat16:
                raise ValueError("DFly block FP8 requires BF16 activations")
            for layer in head.layers:
                for module, names in ((layer.self_attn, ("linear_gate", "q_b_proj", "o_proj")),
                                      (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
                    for name in names:
                        projection = DflyBlockFP8Linear(getattr(module, name))
                        setattr(module, name, projection)
                        projections.append(projection)
        # The native attention sink is released in both BF16 and FP32.
        for name, parameter in head.named_parameters():
            if name.endswith(".learnable_sink_param") and name in state and state[name].dtype in (
                torch.bfloat16, torch.float32
            ):
                parameter.data = parameter.data.to(dtype=state[name].dtype)
        strict_load(head, state)
        if projections:
            # Validate all scales at load time, before any GEMM or graph capture.
            scales = torch.cat([p.weight_scale_inv.flatten() for p in projections])
            if not (torch.isfinite(scales) & (scales > 0)).all():
                raise ValueError("DFly weight_scale_inv must be finite and positive")
            quantize, gemm = _block_fp8_ops()
            for projection in projections:
                projection.quantize, projection.gemm = quantize, gemm
        self.head = head
        self._loaded = True

    def _taps(self, taps, batch):
        if self.cfg.dfly_enable_ihc:
            reduced = {}
            for layer in self.cfg.hidden_state_layers:
                if layer not in taps:
                    raise ValueError(f"missing hidden tap {layer}")
                x = taps[layer]
                if x.ndim not in (3, 4) or x.shape[-2:] != (
                    self.cfg.hc_mult,
                    self.cfg.hidden_size,
                ):
                    raise ValueError(
                        "iHC tap must be [B,channels,H] or [B,T,channels,H]"
                    )
                shape = x.shape[:-2]
                x = self.target_hidden_reduce(
                    x.reshape(-1, self.cfg.hc_mult, self.cfg.hidden_size)
                )
                if x.shape != (
                    shape[0] * (shape[1] if len(shape) == 2 else 1),
                    self.cfg.hidden_size,
                ):
                    raise ValueError("iHC reducer returned an invalid shape")
                reduced[layer] = x.reshape(*shape, self.cfg.hidden_size)
            taps = reduced
        return super()._taps(taps, batch)

    @torch.no_grad()
    def on_prefill(self, view, hidden_taps, first_tokens):
        self._prime(view, hidden_taps)

    def _greedy_from_logits(self, hidden):
        logits = self.target_lm_head(hidden)
        if logits.dtype != torch.float32:
            raise ValueError("HY4 target_lm_head must provide FP32 output")
        return self._sample(logits)[0]

    @torch.no_grad()
    def propose(self, view, hidden_taps, last_tokens):
        ids = self._begin(view)
        if not ids or view.draft_k == 0:
            return self._empty(len(ids), view.draft_k)
        width = view.draft_k + 1
        block = torch.full(
            (len(ids), width),
            self.cfg.dfly_mask_token_id,
            dtype=torch.int64,
            device=self.device,
        )
        block[:, 0] = last_tokens
        positions = view.state.cache_seqlens[:, None].to(
            torch.int64
        ) + self.head.query_offsets[:width]
        contexts = [
            self.target_kv_provider(
                view, kv_layer=kv, index_layer=index, query_positions=positions
            )
            for kv, index in zip(
                self.cfg.dfly_target_kv_layers, self.cfg.dfly_target_index_layer
            )
        ]
        hidden = self.head(
            self.target_embed_tokens(block),
            self._last_taps(ids)[self.cfg.hidden_state_layers[0]],
            positions,
            contexts,
        )
        previous = last_tokens
        tokens, probabilities, confidence = [], [], []
        for step in range(view.draft_k):
            corrected = hidden[:, step + 1]
            if self.cfg.dfly_enable_hidden_correction:
                corrected = self.head.hidden_correction(
                    corrected, self.target_embed_tokens(previous)
                )
            if self.sampling == "greedy":
                previous = self.target_greedy_lm_head(corrected)
                if (previous.shape != (len(ids),) or previous.dtype != torch.int64
                        or previous.device != corrected.device):
                    raise ValueError("HY4 greedy lm_head must return int64 [B] on the hidden device")
                probs = None
            else:
                # Stochastic acceptance requires the full proposal distribution.
                logits = self.target_lm_head(corrected)
                if logits.dtype != torch.float32:
                    raise ValueError("HY4 target_lm_head must provide FP32 output")
                previous, probs = self._sample(logits)
            tokens.append(previous)
            confidence.append(
                self.head.confidence_head.proj(corrected.to(self.head.confidence_head.proj.weight.dtype)).float().sigmoid()
            )
            if probs is not None:
                probabilities.append(probs)
        self._confidence = torch.cat(confidence, dim=1)
        return SpecDraftPlan(
            view.draft_k,
            torch.stack(tokens, dim=1),
            torch.stack(probabilities, dim=1) if probabilities else None,
        )

    @torch.no_grad()
    def on_commit(self, view, acc, verify):
        ids = self._end(view)
        if ids:
            taps = self._taps(verify.hidden_taps, len(ids))
            if any(x.shape[1] != view.draft_k + 1 for x in taps.values()):
                raise ValueError("verify hidden taps must have K+1 positions")
            self._save_taps(view, taps, acc.counts)

    def stats(self):
        return {**super().stats(), "confidence": self._confidence}

    def on_sequences_evicted(self, ids):
        super().on_sequences_evicted(ids)
        self._confidence = None
