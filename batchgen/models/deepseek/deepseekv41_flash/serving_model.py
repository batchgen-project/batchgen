"""DeepSeek-V4.1-Flash-1214 serving network for DP8 prefill and EP8 decode."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from batchgen.contracts.spec_algorithm import CapturedHiddenStates, CaptureSpec
from batchgen.runtime.utils import preserve_module_shapes

from . import serving_hc
from .decode_cuda_graph import DecodeGraphs
from .serving_csa2 import ServingCSA2Attention
from .serving_draft import DraftWeights
from .serving_engram import ServingEngram, build_hash_state, hash_interval
from .serving_ep8 import all_gather_tp_vocab
from .serving_moe import ServingMoE
from .tensor_contract import BackboneConfig
from .vision import (
    IMAGE_TOKEN_ID,
    DeepSeekV41Aligner,
    DeepSeekV41VisionTower,
    merge_image_embeddings,
)
from .worker_runtime import WorkerRuntime

MODULE_CONTRACT = {
    "purpose": "Run shifted HC, CSA2, Engram and routed experts for packed or paged rows.",
    "state_lifetime": "phase",
    "owned_mutable_state": (
        "DeepSeekV41FlashServingModel.layers",
        "DeepSeekV41FlashServingModel.expert_store",
        "DeepSeekV41FlashServingModel.draft",
        "DeepSeekV41FlashServingModel._spec_target",
        "_PrefillTarget.draft",
        "DeepSeekV41FlashServingModel._verify_requested",
        "DeepSeekV41FlashServingModel.graphs",
        "DeepSeekV41FlashServingModel.hash_state",
        "DeepSeekV41FlashServingModel.vision",
        "DeepSeekV41FlashServingModel.aligner",
    ),
    "allowed_collaborators": (
        "batchgen.contracts.spec_algorithm",
        "batchgen.models.deepseek.deepseekv41_flash.decode_cuda_graph",
        "batchgen.models.deepseek.deepseekv41_flash.serving_csa2",
        "batchgen.models.deepseek.deepseekv41_flash.serving_draft",
        "batchgen.models.deepseek.deepseekv41_flash.serving_engram",
        "batchgen.models.deepseek.deepseekv41_flash.serving_ep8",
        "batchgen.models.deepseek.deepseekv41_flash.serving_hc",
        "batchgen.models.deepseek.deepseekv41_flash.serving_moe",
        "batchgen.models.deepseek.deepseekv41_flash.tensor_contract",
        "batchgen.models.deepseek.deepseekv41_flash.vision",
        "batchgen.models.deepseek.deepseekv41_flash.worker_runtime",
        "batchgen.speculative.composition",
        "batchgen.speculative.serving",
        "batchgen.runtime.utils",
    ),
}


def _subset(weights, prefix):
    return {name[len(prefix):]: t for name, t in weights.items() if name.startswith(prefix)}


def _check_layout(layout, rank, comm):
    if (
        layout.world_size != 8 or type(rank) is not int or not 0 <= rank < 8
        or (layout.attention.scheme, layout.attention.group_size) not in (
            (("dp", 1), ("tp", 8)) if layout.phase == "decode" else (("dp", 1),)
        )
    ):
        raise ValueError("V4.1 requires eight ranks and replicated DP or decode TP8 attention")
    expected = {"prefill": ("dp", 1, "streamed"), "decode": ("ep", 8, "resident")}
    if (
        expected.get(layout.phase)
        != (layout.moe.scheme, layout.moe.group_size, layout.moe.residency)
        or layout.attention.residency != layout.moe.residency
    ):
        raise ValueError("V4.1 requires streamed DP8 prefill and resident EP8 decode")
    if layout.phase == "decode" and (
        comm is None or not comm.available or comm.world_size != 8 or comm.rank != rank
    ):
        raise ValueError("V4.1 requires the rank-local EP8 communicator")


class _Block(nn.Module):
    def __init__(self, c, index, weights, device, comm, tp_size=1, tp_rank=0):
        super().__init__()
        self.tp_rank = tp_rank
        self.eps = c.rms_norm_eps
        self.attn = ServingCSA2Attention(c, index, tp_size=tp_size, comm=comm)
        self.ffn = ServingMoE(c, comm, tp_size=tp_size)
        self.capture = index in c.dspark_target_layer_ids
        self.engram = None
        if index in c.engram_layer_ids:
            self.engram_index = c.engram_layer_ids.index(index)
            self.engram = ServingEngram(
                _subset(weights, "engram."), device, c.engram_num_embeddings[self.engram_index]
            )
        self.mixes, self.norms = {}, {}
        for part in ("attn", "ffn"):
            self.mixes[part] = tuple(
                weights[f"hc_{part}_{key}"].to(device, torch.float32, non_blocking=True)
                for key in ("fn", "scale", "base")
            )
            self.norms[part] = weights[part + "_norm.weight"].to(
                device, torch.float32, non_blocking=True
            )

    @property
    def self_attn(self):
        return self.attn

    def forward(
        self, h, pre, batches, hashes, image_mask, *,
        x=None, mixes=None, next_norm=None, next_mixes=None,
    ):
        if self.engram is not None:
            h = self.engram(h, hashes[:, self.engram_index], image_mask)
        # The worker's prefill capture hook reads output[0]. DSpark requires
        # the incoming four-stream mean, before this layer's attention.
        tap = h.mean(-2) if self.capture else None
        if x is None:
            x = serving_hc.hc_pre_rms(h, pre, self.norms["attn"], self.eps)
        if mixes is None:
            mixes = serving_hc.hc_mixes(h, *self.mixes["attn"])
        pre_a, post_a, comb_a = mixes
        y = self.attn(x, batches)
        h, x_ffn, pre_f, post_f, comb_f = serving_hc.hc_post_pre_rms_mixes(
            y, h, post_a, comb_a, pre_a, self.norms["ffn"], self.eps, *self.mixes["ffn"]
        )
        y = self.ffn(x_ffn, image_mask)
        if next_norm is None:
            return tap, serving_hc.hc_post(y, h, post_f, comb_f), pre_f
        if next_mixes is not None:
            h, next_x, n_pre, n_post, n_comb = serving_hc.hc_post_pre_rms_mixes(
                y, h, post_f, comb_f, pre_f, next_norm, self.eps, *next_mixes
            )
            return tap, h, pre_f, next_x, (n_pre, n_post, n_comb)
        h, next_x = serving_hc.hc_post_pre_rms(y, h, post_f, comb_f, pre_f, next_norm, self.eps)
        return tap, h, pre_f, next_x, None


class _Head(nn.Module):
    def __init__(self, weight, device, *, tp_size=1, tp_rank=0, comm=None):
        super().__init__()
        if not 0 <= tp_rank < tp_size or weight.size(0) % tp_size:
            raise ValueError("invalid TP rank or indivisible vocabulary")
        self.tp_size, self.comm = tp_size, comm
        if tp_size > 1:
            if comm is None or comm.world_size != tp_size:
                raise ValueError("expected a matching vocabulary communicator")
            piece = weight.size(0) // tp_size
            weight = weight[tp_rank * piece : (tp_rank + 1) * piece]
        self.register_buffer(
            "weight", weight.to(device, torch.bfloat16, non_blocking=True).contiguous()
        )

    def forward(self, hidden):
        local = F.linear(hidden.to(self.weight.dtype), self.weight)
        return local.float() if self.tp_size == 1 else all_gather_tp_vocab(local, self.comm)


class _PrefillTarget:
    """Keep provider bindings valid when runtime setup precedes decode."""

    has_linear_attention_state = False

    def __init__(self, decode, config, device, weights):
        self.decode = decode
        self.config, self.device = config, device
        self.weights = {
            k: v for k, v in weights.items() if k.startswith("mtp.") and ".ffn." not in k
        }
        self.draft = None

    def mtp_head(self, cfg, draft_type):
        model = self.decode()
        if model is not None:
            return model.mtp_head(cfg, draft_type)
        if self.draft is None:
            self.draft = DraftWeights(self.config, self.weights, self.device)
        return self.draft.get(cfg, draft_type)

    def _target(self):
        model = self.decode()
        if model is None or model.expert_store is None or not model.expert_store.arena.is_mapped:
            raise RuntimeError("DSpark requires resident decode experts")
        return model

    def embed_tokens(self, ids):
        return self._target().embed_tokens(ids)

    def lm_head(self, hidden):
        return self._target().lm_head(hidden)

    def verify_forward(self, **kwargs):
        return self._target().verify_forward(**kwargs)

    def prewarm_verify_graphs(self, **kwargs):
        return self._target().prewarm_verify_graphs(**kwargs)

    @property
    def has_captured_verify_graphs(self):
        model = self.decode()
        return model is not None and model.has_captured_verify_graphs

    def release_verify_graphs(self):
        model = self.decode()
        if model is not None:
            model.release_verify_graphs()


class DeepSeekV41FlashServingModel(WorkerRuntime, nn.Module):
    """All weight binding precedes graph capture. The CPU model is never a backend."""

    model_name = "deepseek_v41"
    dtype = torch.bfloat16
    has_linear_attention_state = False
    _spec_target = None
    _verify_requested = False

    @preserve_module_shapes()
    def __init__(self, *, config, layout, rank, device, comm, max_num_seq, weights):
        super().__init__()
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise RuntimeError("V4.1 serving requires CUDA")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_capability(self.device) not in (
            (9, 0), (10, 0), (10, 3), (12, 0),
        ):
            raise RuntimeError("V4.1 serving requires SM90, SM100, SM103, or SM120")
        _check_layout(layout, rank, comm)
        self.layout, self.rank, self.comm = layout, rank, comm
        tp_size = layout.attention.group_size
        tp_rank = rank % tp_size
        c = self.config = BackboneConfig.from_config(config)
        if c != BackboneConfig():
            raise ValueError("V4.1 serving requires the complete pinned 1214 geometry")
        self.max_length = config.serving_max_length
        self.max_num_seq = max_num_seq
        self._init_runtime()
        self.capture_spec = CaptureSpec(
            c.dspark_target_layer_ids, "pre_layer_hc_mean", c.hidden_size, "deepseek-v41-dspark"
        )
        self.embed_tokens = nn.Embedding.from_pretrained(
            weights["embed.weight"].to(self.device, non_blocking=True), freeze=True
        )
        self.lm_head = _Head(
            weights["head.weight"], self.device, tp_size=tp_size, tp_rank=tp_rank, comm=comm
        )
        self.norm = weights["norm.weight"].to(self.device, torch.float32, non_blocking=True)
        self.hash_state = build_hash_state(c, self.device)
        self.layers = nn.ModuleList(
            _Block(c, i, _subset(weights, f"layers.{i}."), self.device, comm,
                   tp_size, tp_rank)
            for i in range(c.num_hidden_layers)
        )
        self.vision = self.aligner = None
        self.expert_store = self.draft = self.graphs = None
        if layout.phase == "prefill":
            self._bind_vision(weights)
        else:
            self.graphs = DecodeGraphs(
                self.device, c.vocab_size,
                window_shape=(
                    (c.num_hidden_layers, c.head_dim + c.head_dim // 32)
                    if tp_rank == 0 else None
                ),
            )
            self.draft = DraftWeights(c, weights, self.device)

    @property
    def model(self):
        return self

    def shared_phase_weights(self):
        """Share immutable device tensors whose storage survives phase suspension.

        Routed shards, streamed slots, vision and KV pages have separate
        lifetimes. The two phases borrow the same CPU Engram tables but
        hold independent mapping handles.
        """
        shared = {
            "embed.weight": self.embed_tokens.weight,
            "norm.weight": self.norm,
        }
        # Decode can be built first. Never publish a shard as a full head.
        if self.lm_head.weight.size(0) == self.config.vocab_size:
            shared["head.weight"] = self.lm_head.weight
        for i, layer in enumerate(self.layers):
            prefix = f"layers.{i}."
            for name, norm in layer.norms.items():
                shared[prefix + name + "_norm.weight"] = norm
                for suffix, tensor in zip(
                    ("fn", "scale", "base"), layer.mixes[name], strict=True
                ):
                    shared[f"{prefix}hc_{name}_{suffix}"] = tensor
            engram = layer.engram
            if engram is not None:
                shared[prefix + "engram.wkv.weight"] = engram.weight
                shared[prefix + "engram.wkv.scale"] = engram.scale
                shared[prefix + "engram.q_weight"] = engram.q_weight
                shared[prefix + "engram.k_weight"] = engram.k_weight
        if self._spec_target is not None and self._spec_target.draft is not None:
            shared.update(self._spec_target.draft.dense)
        return shared

    def attach_decode_provider(self, decode, weights):
        self._spec_target = _PrefillTarget(decode, self.config, self.device, weights)

    def adopt_staged_draft(self, prefill):
        staged = prefill.get_spec_target_interface().draft
        if staged is not None:
            if staged.bound or staged.config != self.config:
                raise RuntimeError("incompatible staged DSpark head")
            staged.experts = self.draft.experts
            self.draft = staged
            self._verify_requested = True

    def get_spec_target_interface(self):
        if self.layout.phase == "decode":
            return self
        if self._spec_target is None:
            raise RuntimeError("DSpark requires a decode provider for prefill")
        return self._spec_target

    @property
    def draft_expert_weights(self):
        return self.draft.experts

    def bind_draft_experts(self):
        self.draft.bind(self.expert_store, self.comm, self.draft_parallel_width,
                        tp_size=self.layout.attention.group_size)

    def mtp_head(self, cfg, draft_type):
        if self.layout.phase == "prefill":
            return self.get_spec_target_interface().mtp_head(cfg, draft_type)
        head = self.draft.get(cfg, draft_type)
        self._verify_requested = True
        return head

    def seal(self):
        if self._verify_requested and not self.has_captured_verify_graphs:
            raise RuntimeError("DSpark verify graphs must be captured before readiness")
        super().seal()

    def create_dspark_executor(
        self, *, state, prefill_view, compact_fn, event_factory, kv_offload,
        resume_view, control, sampling="greedy", temperature=1.0,
    ):
        """Bind the shared chain executor to this rank's paged verify transaction."""
        from batchgen.speculative.composition import (
            compose_model_decode_executor,
        )
        from batchgen.speculative.serving import ServingSpecPolicy

        if self.layout.phase != "decode" or self.pool is None:
            raise RuntimeError("DSpark requires prewarmed V4.1 decode pools")
        if control is None:
            raise ValueError("DSpark EP8 requires a synchronized draft depth")
        if (
            state.cache_seqlens.device != self.device
            or getattr(state.hidden_taps, "capture_spec", None) != self.capture_spec
            or self.draft.cfg.capture_spec != self.capture_spec
        ):
            raise ValueError("DSpark requires this target's ordered pre-layer HC mean taps")

        def metadata(view, ids):
            def capture(layer, k, v):
                kv_offload.capture(view, layer=layer, k=k, v=v)

            return dict(
                sequence_ids=view.plan.batch_key,
                prefix_lengths=view.state.cache_seqlens,
                valid_token_widths=view.write_widths,
                kv_capture=capture,
            )

        executor = compose_model_decode_executor(
            model=self, model_name=self.model_name, algorithm_name="dspark",
            algorithm_config=self.draft.cfg, state=state, prefill_view=prefill_view,
            verify_metadata=metadata, compact_fn=compact_fn, event_factory=event_factory,
            kv_offload=kv_offload, resume_view=resume_view,
            sampling=sampling, temperature=temperature,
        )
        # The local active count can be zero while peers draft. Respect the
        # cohort vote so every peer enters the same three draft collectives.
        executor.policy = ServingSpecPolicy(control, self.draft.cfg.block_size)
        if sampling == "stochastic":
            executor.algorithm.uniform = control.uniform
        return executor

    def _bind_vision(self, weights):
        c = self.config.vision_config
        with torch.device("meta"):
            self.vision = DeepSeekV41VisionTower(c)
            self.aligner = DeepSeekV41Aligner(c)
        for name in ("vision", "aligner"):
            state = {
                key: t.to(
                    self.device, torch.float32 if "norm" in key else self.dtype,
                    non_blocking=True,
                )
                for key, t in _subset(weights, name + ".").items()
            }
            module = getattr(self, name)
            module.load_state_dict(state, assign=True, strict=True)
            module.requires_grad_(False)
        for name in ("image_start", "image_end", "image_newline"):
            setattr(self, name, weights[name].to(self.device, self.dtype, non_blocking=True))

    def encode_image(self, patches, n_h, n_w):
        if self.vision is None:
            raise ValueError("vision is only available during prefill")
        features = self.vision(patches.to(self.device, self.dtype), n_h, n_w)
        return self.aligner(features, n_h, n_w)

    def _embed(self, ids, counts, images, token_types):
        h = self.embed_tokens(ids)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        if images is not None:
            if self.vision is None or len(images) != len(counts):
                raise ValueError("expected image spans per prefill sequence")
            offset = 0
            for n, sample in zip(counts, images, strict=True):
                last = 0
                for img in sample or ():
                    end = img.start + img.types.numel()
                    if img.start < last or end > n:
                        raise ValueError("overlapping or out-of-range image span")
                    mask[offset + img.start:offset + end] = True
                    last = end
                if sample:
                    merge_image_embeddings(
                        [sample], h[offset:offset + n].unsqueeze(0),
                        encode_image=self.encode_image, image_start=self.image_start,
                        image_end=self.image_end, image_newline=self.image_newline,
                    )
                offset += n
        if token_types is not None:
            if token_types.shape != ids.shape:
                raise ValueError("expected one token type per packed token")
            supplied = token_types.to(self.device, non_blocking=True) >= 0
            torch._assert_async((mask == supplied).all(), "token types disagree with image spans")
        torch._assert_async(
            ((ids != IMAGE_TOKEN_ID) | mask).all(), "image token without vision inputs"
        )
        return h, mask

    def _network(
        self, ids, batches, *, tail_rows=None, images=None, token_types=None, layer_probe=None
    ):
        counts = [len(batch.starts) * batch.width for batch in batches]
        if ids.ndim != 1 or ids.numel() != sum(counts) or ids.device != self.device:
            raise ValueError("V4.1 expects one packed token for every CSA2 query")
        h, image_mask = self._embed(ids, counts, images, token_types)
        hashes = []
        for batch, row, mask in zip(
            batches, ids.split(counts), image_mask.split(counts), strict=True
        ):
            shape = (len(batch.starts), batch.width)
            hashes.append(hash_interval(self.hash_state, batch, row.view(shape), mask.view(shape)))
        hashes = torch.cat(hashes)
        h = h.unsqueeze(1).expand(-1, self.config.hc_mult, -1).contiguous()
        pre = h.new_zeros(h.shape[:-1], dtype=torch.float32)
        pre[:, 0] = 1
        taps = CapturedHiddenStates(capture_spec=self.capture_spec)
        x = mixes = None
        for i, layer in enumerate(self.layers):
            following = self.layers[i + 1] if i + 1 < len(self.layers) else None
            if following is not None and following.engram is None and not following.capture:
                tap, h, pre, x, mixes = layer(
                    h, pre, batches, hashes, image_mask, x=x, mixes=mixes,
                    next_norm=following.norms["attn"], next_mixes=following.mixes["attn"],
                )
            else:
                tap, h, pre = layer(h, pre, batches, hashes, image_mask, x=x, mixes=mixes)
                x = mixes = None
            if tap is not None:
                taps[i] = tap
            if layer_probe is not None:
                layer_probe(i, layer, None)
        if tail_rows is not None:
            if not tail_rows.numel():
                return None, taps
            h, pre = h.index_select(0, tail_rows), pre.index_select(0, tail_rows)
        collapsed = serving_hc.hc_pre_rms(h, pre, self.norm, self.config.rms_norm_eps)
        return self.lm_head(collapsed), taps


def create_serving_model(*, config, layout, rank, device, comm, max_num_seq, weights):
    """Factory used by the phase manager before installing its weight wrappers."""
    return DeepSeekV41FlashServingModel(
        config=config, layout=layout, rank=rank, device=device, comm=comm,
        max_num_seq=max_num_seq, weights=weights,
    ).eval()
