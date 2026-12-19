"""Shape, name, sharding and storage contracts for DeepSeek V4.1 Flash."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from functools import lru_cache
from types import MappingProxyType
from typing import Any

import torch

from batchgen_kernels.ue8m0 import decode_ue8m0

from .vision import VisionConfig

MODULE_CONTRACT = {
    "purpose": "Name, shard and decode V4.1 Flash checkpoint tensors per rank.",
    "state_lifetime": "process",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.vision",
        "batchgen_kernels.ue8m0",
    ),
}


def _get(obj, name, default=None):
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


@dataclass(frozen=True)
class BackboneConfig:
    """CPU reference geometry, named like the HF text config.

    The released ratio list includes three trailing, window-only MTP stages.
    Small models may supply just the backbone ratios. Set vision_config=None
    and engram_layer_ids=() for a text-only model without conditional memory.
    """

    vocab_size: int = 129280
    hidden_size: int = 5120
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    head_dim: int = 512
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    qk_rope_head_dim: int = 64
    rms_norm_eps: float = 1e-20
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    moe_intermediate_size: int = 2304
    swiglu_limit: float = 10.0
    routed_scaling_factor: float = 1.5
    sliding_window: int = 128
    max_position_embeddings: int = 1048576
    compress_ratios: tuple[int, ...] = (0, 0) + (2,) * 18 + (1,) * 20 + (0,) * 3
    kv_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    candidate_source_layer_id: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    rope_theta: float = 10000
    compress_rope_theta: float = 160000
    original_seq_len: int = 65536
    rope_factor: float = 16
    beta_fast: float = 32
    beta_slow: float = 1
    engram_layer_ids: tuple[int, ...] = (1, 14)
    engram_num_embeddings: tuple[int, ...] = (384006168, 384016682)
    engram_head_dim: int = 256
    engram_n_heads: int = 8
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_pad_token_id: int = 2
    engram_compressed_vocab_size: int = 99092
    vision_config: VisionConfig | None = VisionConfig()
    num_nextn_predict_layers: int = 3
    dspark_target_layer_ids: tuple[int, ...] = (37, 38, 39)
    dspark_n_routed_experts: int = 128
    dspark_num_experts_per_tok: int = 3
    dspark_block_size: int = 5
    dspark_noise_token_id: int = 128799
    dspark_markov_rank: int = 256

    @classmethod
    def from_config(cls, config=None):
        """Adapt flat objects, reference ModelArgs and nested HF configs."""
        if config is None:
            return cls()
        if isinstance(config, cls):
            return config
        text = _get(config, "text_config", config)
        rope = _get(text, "rope_scaling")
        aliases = {
            "hidden_size": "dim",
            "num_hidden_layers": "n_layers",
            "num_attention_heads": "n_heads",
            "qk_rope_head_dim": "rope_head_dim",
            "moe_intermediate_size": "moe_inter_dim",
            "num_experts_per_tok": "n_activated_experts",
            "routed_scaling_factor": "route_scale",
            "rms_norm_eps": "norm_eps",
            "sliding_window": "window_size",
            "max_position_embeddings": "max_seq_len",
            "kv_source_layer_ids": "kv_source_layers",
            "index_source_layer_ids": "index_source_layers",
            "candidate_source_layer_id": "candidate_source_layer",
            "num_nextn_predict_layers": "n_mtp_layers",
            "dspark_target_layer_ids": "target_layer_ids",
            "dspark_num_experts_per_tok": "dspark_n_activated_experts",
            "engram_pad_token_id": "engram_pad_id",
        }
        values = {}
        for f in fields(cls):
            if f.name == "vision_config":
                continue
            default = (
                _get(text, aliases[f.name], f.default)
                if f.name in aliases
                else f.default
            )
            values[f.name] = _get(text, f.name, default)
        for name, key in (
            ("rope_factor", "factor"),
            ("original_seq_len", "original_max_position_embeddings"),
            ("beta_fast", "beta_fast"),
            ("beta_slow", "beta_slow"),
        ):
            values[name] = _get(rope, key, values[name])
        # In an external text config, omitted optional towers do not imply
        # the released ViT or the two large conditional-memory tables.
        if _get(text, "engram_layer_ids") is None:
            values["engram_layer_ids"] = ()
        if values["num_hidden_layers"] < cls.num_hidden_layers:
            for name, disabled in (
                ("dspark_target_layer_ids", ()),
                ("candidate_source_layer_id", -1),
            ):
                if _get(text, name, _get(text, aliases[name])) is None:
                    values[name] = disabled
        vision = _get(config, "vision_config")
        if vision is None and _get(config, "vision_n_layers", 0):
            vision = config
        if vision is not None and _get(
            vision, "vision_n_layers", _get(vision, "num_hidden_layers", 1)
        ):
            args = {}
            for name, key in (
                ("vision_dim", "hidden_size"),
                ("vision_n_layers", "num_hidden_layers"),
                ("vision_n_heads", "num_attention_heads"),
                ("vision_inter_dim", "intermediate_size"),
                ("vision_patch_size", "patch_size"),
                ("vision_downsample_ratio", "downsample_ratio"),
                ("vision_rope_theta", "rope_theta"),
            ):
                default = getattr(VisionConfig, name)
                if vision is not config:
                    default = _get(vision, key, default)
                args[name] = _get(vision, name, default)
            values["vision_config"] = VisionConfig(
                **args, dim=values["hidden_size"]
            )
        else:
            values["vision_config"] = None
        return cls(**values)

    def __post_init__(self):
        for f in fields(self):
            if isinstance(f.default, tuple):
                object.__setattr__(self, f.name, tuple(getattr(self, f.name)))
        # A zero override in inference ModelArgs means to reuse the backbone MoE.
        if not self.dspark_n_routed_experts:
            object.__setattr__(
                self, "dspark_n_routed_experts", self.n_routed_experts
            )
        if not self.dspark_num_experts_per_tok:
            object.__setattr__(
                self, "dspark_num_experts_per_tok", self.num_experts_per_tok
            )
        n = self.num_hidden_layers
        ratios = self.compress_ratios
        if (
            n < 1
            or self.num_nextn_predict_layers < 0
            or len(ratios) not in (n, n + self.num_nextn_predict_layers)
            or any(r not in (0, 1, 2) for r in ratios)
            or any(ratios[n:])
        ):
            raise ValueError("expected one ratio per layer and window-only MTP")
        for ids in (
            self.kv_source_layer_ids,
            self.index_source_layer_ids,
            self.engram_layer_ids,
            self.dspark_target_layer_ids,
        ):
            if len(set(ids)) != len(ids) or any(not 0 <= i < n for i in ids):
                raise ValueError(f"invalid layer ids {ids}")
        for i, r in enumerate(ratios[:n]):
            owner = i in self.kv_source_layer_ids
            index = i in self.index_source_layer_ids
            first = r and (i == 0 or ratios[i - 1] != r)
            if (
                (owner and not index)
                or (index and not r)
                or (first and not owner)
            ):
                raise ValueError(
                    f"invalid compressed KV or index source at layer {i}"
                )
        candidate = self.candidate_source_layer_id
        if candidate >= 0 and (
            candidate not in self.index_source_layer_ids
            or min(self.candidate_block_size, self.candidate_topk_blocks) < 1
            or any(i > candidate for i in self.kv_source_layer_ids)
        ):
            raise ValueError(
                "candidate consumers must share their source's KV pool"
            )
        if (
            self.o_groups < 1
            or self.num_attention_heads % self.o_groups
            or self.hidden_size % 2
            or self.moe_intermediate_size % 2
            or self.head_dim % 2
            or self.index_head_dim % 2
            or self.qk_rope_head_dim % 2
            or self.qk_rope_head_dim > min(self.head_dim, self.index_head_dim)
            or min(
                self.vocab_size,
                self.hidden_size,
                self.moe_intermediate_size,
                self.q_lora_rank,
                self.o_lora_rank,
                self.qk_rope_head_dim,
                self.hc_mult,
                self.hc_sinkhorn_iters,
                self.sliding_window,
                self.num_attention_heads,
                self.max_position_embeddings,
            )
            < 1
            or self.index_source_layer_ids
            and min(self.index_n_heads, self.index_topk) < 1
            or self.n_shared_experts != 1
            or not 0 < self.num_experts_per_tok <= self.n_routed_experts
        ):
            raise ValueError("invalid attention, HC or MoE geometry")
        if self.engram_layer_ids and (
            self.engram_head_dim % 32
            or self.engram_max_ngram_size < 2
            or min(
                self.engram_n_heads,
                self.engram_head_dim,
                self.engram_vocab_size,
                self.engram_compressed_vocab_size,
            )
            < 1
        ):
            raise ValueError("invalid Engram geometry")
        if (
            self.vision_config is not None
            and self.vision_config.dim != self.hidden_size
        ):
            raise ValueError("vision aligner width differs from hidden size")


# The target reads tied mtp embed/head tables straight from the backbone, so
# only this exact direct form is skipped; mtp Markov tables stay contracted.
_TIED_TARGET = re.compile(r"mtp\.(0|[1-9][0-9]*)\.(?:embed|head)\.weight")

_RENAMES = {
    "self_attn": "attn",
    "weight_scale_inv": "scale",
    "e_score_correction_bias": "bias",
    "e_score_correction_bias_vl": "bias_vl",
}
_RENAMES_TEXT = {**_RENAMES, "mlp": "ffn"}


@dataclass(frozen=True)
class TensorSpec:
    """Placement of one normalized checkpoint tensor on a rank.

    ``shard_dim``: dimension split evenly over ranks; ``None`` replicates.
    ``expert_id``: global routed-expert id; each rank keeps one contiguous
        range of experts and names retain the global id.
    ``row_pad``: Engram tables split dim 0 as ``ceil(rows / world_size)``
        rows per rank, padding the tail rank with zeros (``"zero"``) or
        numerical one (``"one"``, byte 127 for UE8M0 exponent bytes).
    ``codec``: post-shard storage conversion (``"wo_a"``, ``"wo_a_scale"``
        or ``"fp4"``).
    """

    group: str
    shard_dim: int | None = None
    expert_id: int | None = None
    row_pad: str | None = None
    codec: str | None = None


def normalize_checkpoint_key(name: str, config: Any = None) -> str | None:
    """Resolve a raw checkpoint name, rejecting names outside the contract.

    ``None`` marks a tensor the runtime never materializes: the direct tied
    ``mtp.{i}.embed.weight`` / ``mtp.{i}.head.weight`` backbone views.
    """
    cfg = BackboneConfig.from_config(config)
    parts = name.removeprefix("model.").split(".")
    renames = _RENAMES if parts[0] == "vision" else _RENAMES_TEXT
    key = ".".join(renames.get(part, part) for part in parts)
    tied = _TIED_TARGET.fullmatch(key)
    if tied and int(tied.group(1)) < cfg.num_nextn_predict_layers:
        return None
    if key not in _weight_contract(cfg):
        raise ValueError(f"unknown checkpoint tensor {name}")
    return key


def dequantize_wo_a(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Expand 32x32 UE8M0 block scales over an FP8 wo_a shard, as BF16."""
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
        raise ValueError("wo_a expects an FP8 E4M3FN weight matrix")
    rows, cols = weight.shape
    if rows % 32 or cols % 32 or scale.shape != (rows // 32, cols // 32):
        raise ValueError("wo_a expects one UE8M0 scale per 32x32 block")
    scales = decode_ue8m0(scale)
    blocks = weight.unflatten(0, (-1, 32)).unflatten(-1, (-1, 32))
    return (
        (blocks.float() * scales[:, None, :, None])
        .reshape_as(weight)
        .bfloat16()
    )


def view_fp4_weight(weight: torch.Tensor) -> torch.Tensor:
    """View packed low-nibble-first FP4 bytes as unsigned pair codes."""
    if weight.ndim != 2 or weight.dtype not in (
        torch.int8,
        torch.uint8,
        getattr(torch, "float4_e2m1fn_x2", None),
    ):
        raise ValueError("expected packed FP4 weight bytes stored as int8")
    raw = weight.view(torch.uint8)
    packed = getattr(torch, "float4_e2m1fn_x2", None)
    return raw if packed is None else raw.view(packed)


def _add_block(add, prefix: str, group: str, n_experts: int, vl: bool):
    add(f"{prefix}.attn_norm.weight", group)
    add(f"{prefix}.ffn_norm.weight", group)
    for stream in ("attn", "ffn"):
        for part in ("fn", "scale", "base"):
            add(f"{prefix}.hc_{stream}_{part}", group)
    attn = f"{prefix}.attn"
    add(f"{attn}.attn_sink", group, shard_dim=0)
    add(f"{attn}.q_norm.weight", group)
    add(f"{attn}.kv_norm.weight", group)
    for proj, dim, codec in (
        ("wq_a", None, None),
        ("wq_b", 0, None),
        ("wkv", None, None),
        ("wo_a", 0, "wo_a"),
        ("wo_b", 1, None),
    ):
        add(f"{attn}.{proj}.weight", group, shard_dim=dim, codec=codec)
        add(
            f"{attn}.{proj}.scale",
            group,
            shard_dim=dim,
            codec="wo_a_scale" if codec else None,
        )
    ffn = f"{prefix}.ffn"
    add(f"{ffn}.gate.weight", group)
    add(f"{ffn}.gate.bias", group)
    if vl:
        add(f"{ffn}.gate.bias_vl", group)
    for w in ("w1", "w2", "w3"):
        add(f"{ffn}.shared_experts.{w}.weight", group)
        add(f"{ffn}.shared_experts.{w}.scale", group)
    for e in range(n_experts):
        for w in ("w1", "w2", "w3"):
            add(
                f"{ffn}.experts.{e}.{w}.weight",
                group,
                expert_id=e,
                codec="fp4",
            )
            add(f"{ffn}.experts.{e}.{w}.scale", group, expert_id=e)


def build_v41_weight_contract(config: Any = None) -> dict[str, TensorSpec]:
    """Enumerate every normalized checkpoint tensor and its placement."""
    return dict(_weight_contract(BackboneConfig.from_config(config)))


@lru_cache(maxsize=1)
def _weight_contract(cfg: BackboneConfig) -> Mapping[str, TensorSpec]:
    """Share a read-only index of frozen tensor specs across lookups."""
    vl = cfg.vision_config is not None
    contract: dict[str, TensorSpec] = {}

    def add(name: str, group: str, **kwargs):
        if name in contract:
            raise ValueError(f"contract enumerated {name} twice")
        contract[name] = TensorSpec(group, **kwargs)

    add("embed.weight", "embed", shard_dim=0)
    add("head.weight", "head", shard_dim=0)
    add("norm.weight", "norm")
    if vl:
        for token in ("image_start", "image_end", "image_newline"):
            add(token, "image_delimiters")
        add("vision.patch_embed.proj.weight", "vision")
        add("vision.patch_embed.proj.bias", "vision")
        for b in range(cfg.vision_config.vision_n_layers):
            block = f"vision.blocks.{b}"
            add(f"{block}.norm1.weight", "vision")
            add(f"{block}.attn.wqkv.weight", "vision")
            add(f"{block}.attn.wqkv.bias", "vision")
            add(f"{block}.attn.wo.weight", "vision")
            add(f"{block}.attn.wo.bias", "vision")
            add(f"{block}.norm2.weight", "vision")
            add(f"{block}.mlp.w1.weight", "vision")
            add(f"{block}.mlp.w2.weight", "vision")
        add("vision.norm.weight", "vision")
        for w in ("w1", "w2"):
            add(f"aligner.{w}.weight", "aligner")
            add(f"aligner.{w}.bias", "aligner")
    for i in cfg.engram_layer_ids:
        group, engram = f"engram_L{i}", f"layers.{i}.engram"
        add(f"{engram}.embed.weight", group, shard_dim=0, row_pad="zero")
        add(f"{engram}.embed.scale", group, shard_dim=0, row_pad="one")
        add(f"{engram}.wkv.weight", group)
        add(f"{engram}.wkv.scale", group)
        add(f"{engram}.q_weight", group)
        add(f"{engram}.k_weight", group)
    for i in range(cfg.num_hidden_layers):
        group = f"layers.{i}"
        _add_block(add, group, group, cfg.n_routed_experts, vl)
        attn = f"{group}.attn"
        if i in cfg.kv_source_layer_ids:
            add(f"{attn}.compressor.norm.weight", group)
            add(f"{attn}.compressor.wkv.weight", group)
            if cfg.compress_ratios[i] > 1:
                add(f"{attn}.compressor.wgate.weight", group)
            add(f"{attn}.indexer.wk.weight", group)
            add(f"{attn}.indexer.k_norm.weight", group)
        if i in cfg.index_source_layer_ids:
            add(f"{attn}.indexer.weights_proj.weight", group, shard_dim=0)
            add(f"{attn}.indexer.wq_b.weight", group, shard_dim=0)
            add(f"{attn}.indexer.wq_b.scale", group, shard_dim=0)
    last = cfg.num_nextn_predict_layers - 1
    for m in range(cfg.num_nextn_predict_layers):
        group = f"mtp.{m}"
        _add_block(add, group, group, cfg.dspark_n_routed_experts, vl)
        if m == 0:
            add("mtp.0.main_proj.weight", group)
            add("mtp.0.main_proj.scale", group)
            add("mtp.0.main_norm.weight", group)
        if m == last:
            add(f"{group}.norm.weight", group)
            add(f"{group}.markov_head.embed.weight", group, shard_dim=0)
            add(f"{group}.markov_head.head.weight", group, shard_dim=0)
            add(f"{group}.confidence_head.proj.weight", group)
    return MappingProxyType(contract)


def _shard(
    key: str, value: torch.Tensor, dim: int, rank: int, world_size: int
) -> torch.Tensor:
    if world_size == 1:
        return value
    if value.ndim <= dim:
        raise ValueError(f"{key} has no dimension {dim} to split")
    size = value.size(dim)
    if size % world_size:
        raise ValueError(
            f"{key} dimension {dim} of {size} does not split over "
            f"{world_size} ranks"
        )
    piece = size // world_size
    return value.narrow(dim, rank * piece, piece).contiguous()


def _shard_rows(
    key: str, value: torch.Tensor, rank: int, world_size: int, pad: str
) -> torch.Tensor:
    if value.ndim < 2:
        raise ValueError(f"{key} must be a row table")
    rows = value.size(0)
    per = -(-rows // world_size)
    start = min(rank * per, rows)
    piece = value[start : min(start + per, rows)]
    missing = per - piece.size(0)
    if not missing:
        return piece
    shape = (missing, *value.shape[1:])
    if value.element_size() == 1:
        filler = torch.full(
            shape, 127 if pad == "one" else 0, dtype=torch.uint8
        )
        return torch.cat((piece.view(torch.uint8), filler)).view(value.dtype)
    filler = torch.full(shape, 1 if pad == "one" else 0, dtype=value.dtype)
    return torch.cat((piece, filler))


def convert_checkpoint(
    state: Mapping[str, torch.Tensor],
    config: Any = None,
    *,
    rank: int = 0,
    world_size: int = 1,
    require_complete: bool = False,
) -> dict[str, torch.Tensor]:
    """Shard, place and decode one rank's tensors from a checkpoint subset."""
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("rank must lie within world_size")
    cfg = BackboneConfig.from_config(config)
    contract = _weight_contract(cfg)
    bounds = {}
    for prefix, total in (
        ("layers.", cfg.n_routed_experts),
        ("mtp.", cfg.dspark_n_routed_experts),
    ):
        if prefix == "mtp." and not cfg.num_nextn_predict_layers:
            continue
        if total % world_size:
            raise ValueError(
                f"{total} routed experts do not split over {world_size} ranks"
            )
        per = total // world_size
        bounds[prefix] = (rank * per, (rank + 1) * per)
    specs: dict[str, TensorSpec] = {}
    out: dict[str, torch.Tensor] = {}
    for raw, value in state.items():
        key = normalize_checkpoint_key(raw, cfg)
        if key is None:
            continue
        if key in specs:
            raise ValueError(f"duplicate checkpoint tensor {key}")
        spec = contract[key]
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
            raise ValueError(f"{key} must be a CPU tensor")
        specs[key] = spec
        if spec.expert_id is not None:
            low, high = bounds["mtp." if key.startswith("mtp.") else "layers."]
            if not low <= spec.expert_id < high:
                continue
        if spec.row_pad is not None:
            value = _shard_rows(key, value, rank, world_size, spec.row_pad)
        elif spec.shard_dim is not None:
            value = _shard(key, value, spec.shard_dim, rank, world_size)
        if spec.codec == "fp4":
            value = view_fp4_weight(value)
        out[key] = value
    if require_complete and (missing := contract.keys() - specs.keys()):
        raise ValueError(
            f"missing {len(missing)} checkpoint tensors, including {min(missing)}"
        )
    for key, spec in specs.items():
        if spec.codec == "wo_a":
            scale_key = key.removesuffix("weight") + "scale"
            if scale_key not in out:
                raise ValueError(f"{key} is missing its UE8M0 scale")
            out[key] = dequantize_wo_a(out[key], out.pop(scale_key))
    for key, spec in specs.items():
        if spec.codec == "wo_a_scale" and key in out:
            raise ValueError(f"orphan wo_a scale {key}")
    return out
