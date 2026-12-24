# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0

"""Kimi-K3 prefill-only MoonViT-V2 image encoder and PatchMergerV2."""

from contextlib import nullcontext
from dataclasses import dataclass, fields

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from batchgen.models.moonshotai.kimi_k3.config import (
    K3_DEFAULT_MEDIA_PLACEHOLDER_TOKEN_ID as MEDIA_PAD_ID,
)
from batchgen.runtime.utils import preserve_module_shapes

MODULE_CONTRACT = {
    "purpose": "Encode Kimi images and replace prompt-relative media pads before layer zero.",
    "state_lifetime": "phase",
    "owned_mutable_state": ("KimiK3VisionTower.vision_tower", "KimiK3VisionTower.mm_projector"),
    "allowed_collaborators": ("batchgen.models.moonshotai.kimi_k3.config", "batchgen.runtime.utils"),
}


@dataclass(frozen=True)
class MoonViTV2Config:
    """The checkpoint parser pins the released geometry as well as the operators."""

    vt_num_hidden_layers: int = 27
    vt_hidden_size: int = 1024
    vt_intermediate_size: int = 4096
    vt_num_attention_heads: int = 12
    qkv_hidden_size: int = 1536
    patch_size: int = 14
    init_pos_emb_height: int = 64
    init_pos_emb_width: int = 64
    init_pos_emb_time: int = 4
    mm_hidden_size: int = 1024
    text_hidden_size: int = 7168
    merge_kernel_size: tuple[int, int] = (2, 2)
    merge_type: str = "sd2_tpool"
    norm_type: str = "rmsnorm"
    activation_func: str = "gelu_pytorch_tanh"
    mlp_type: str = "mlp2"
    attn_bias: bool = False
    linear_bias: bool = False
    patch_embed_proj_bias: bool = False
    pos_emb_type: str = "divided_fixed"
    pos_emb_interpolation_mode: str = "bilinear"
    mm_projector_type: str = "patchmergerv2"
    projector_hidden_act: str = "gelu"
    projector_ln_eps: float = 1e-5
    _attn_implementation: str = "flash_attention_2"

    @classmethod
    def from_hf_dict(cls, vision_config: dict) -> "MoonViTV2Config":
        if not isinstance(vision_config, dict):
            raise ValueError("Expected a Kimi vision_config dictionary")
        values = dict(vision_config)
        if isinstance(values.get("merge_kernel_size"), list):
            values["merge_kernel_size"] = tuple(values["merge_kernel_size"])
        unknown = values.keys() - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unsupported vision_config fields: {sorted(unknown)}")
        for field in fields(cls):
            if field.name not in values:
                raise ValueError(f"Missing vision_config.{field.name}")
            if values[field.name] != field.default:
                raise ValueError(f"Expected vision_config.{field.name}={field.default!r}")
        return cls(**values)

    def __post_init__(self):
        # Reduced widths can be constructed directly for numerical checks.
        for field in fields(self):
            value = getattr(self, field.name)
            if type(field.default) is int:
                if type(value) is not int or value <= 0:
                    raise ValueError(f"{field.name} must be a positive integer")
            elif type(value) is not type(field.default) or value != field.default:
                raise ValueError(f"Unsupported {field.name}={value!r}")
        if any(type(size) is not int for size in self.merge_kernel_size):
            raise ValueError("merge_kernel_size requires integer dimensions")
        if self.vt_hidden_size != self.mm_hidden_size:
            raise ValueError("mm_hidden_size must match vt_hidden_size")
        if self.qkv_hidden_size % (4 * self.vt_num_attention_heads):
            raise ValueError("2D RoPE requires qkv_hidden_size / heads divisible by four")

    @property
    def head_dim(self):
        return self.qkv_hidden_size // self.vt_num_attention_heads


def _image_grids(pixel_values, grid_thw):
    """Read only host metadata. A patch grid describes exactly one still image."""
    if (not isinstance(grid_thw, torch.Tensor) or grid_thw.device.type != "cpu"
            or grid_thw.dtype != torch.int64 or grid_thw.ndim != 2
            or grid_thw.shape[1] != 3 or not len(grid_thw)):
        raise ValueError("Expected nonempty CPU int64 grid_thw [images, 3]")
    grids = [tuple(map(int, row)) for row in grid_thw]
    for t, h, w in grids:
        if t != 1 or h <= 0 or w <= 0 or h % 2 or w % 2:
            raise ValueError("Image grid_thw requires T=1 and positive even H and W")
    if (not isinstance(pixel_values, torch.Tensor) or pixel_values.dtype != torch.bfloat16
            or pixel_values.ndim != 4 or pixel_values.shape[1] != 3
            or pixel_values.shape[2] == 0 or pixel_values.shape[2] != pixel_values.shape[3]
            or len(pixel_values) != sum(h * w for _, h, w in grids)):
        raise ValueError("Expected BF16 pixel_values [sum(H*W), 3, patch_size, patch_size]")
    return grids


def _linear(in_features, out_features):
    return nn.Linear(in_features, out_features, bias=False, dtype=torch.bfloat16)


class _RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.eps = eps

    def forward(self, x):
        fp = x.float()
        normalized = fp * torch.rsqrt(fp.square().mean(dim=-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(x.dtype)


class _PositionEmbedding(nn.Module):
    """divided_fixed adds only the learned spatial table for a single frame."""

    def __init__(self, cfg):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(
            cfg.init_pos_emb_height, cfg.init_pos_emb_width, cfg.vt_hidden_size,
            dtype=torch.bfloat16,
        ))

    def forward(self, h, w):
        table = self.weight
        if table.shape[:2] != (h, w):
            table = F.interpolate(
                table.permute(2, 0, 1)[None], (h, w), mode="bilinear", align_corners=False
            )[0].permute(1, 2, 0)
        return table.flatten(0, 1)


class _PatchEmbed(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.proj = nn.Conv2d(
            3, cfg.vt_hidden_size, cfg.patch_size, stride=cfg.patch_size,
            bias=False, dtype=torch.bfloat16,
        )
        self.pos_emb = _PositionEmbedding(cfg)

    def forward(self, patches, h, w):
        return self.proj(patches).flatten(1) + self.pos_emb(h, w)


def _rope_2d(h, w, head_dim, device):
    """Each adjacent pair rotates together. Pairs alternate x then y per frequency."""
    freq = torch.arange(0, head_dim, 4, device=device, dtype=torch.float32)
    freq = 1.0 / (10000.0 ** (freq / head_dim))
    pos = torch.arange(h * w, device=device, dtype=torch.float32)
    xy = torch.stack((pos % w, pos // w), dim=-1)
    angles = (xy[:, None, :] * freq[:, None]).reshape(h * w, 1, head_dim // 2)
    return torch.polar(torch.ones_like(angles), angles)


def _rotate(x, phases):
    pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * phases).flatten(-2).to(x.dtype)


class _MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc0 = _linear(cfg.vt_hidden_size, cfg.vt_intermediate_size)
        self.fc1 = _linear(cfg.vt_intermediate_size, cfg.vt_hidden_size)

    def forward(self, x):
        return self.fc1(F.gelu(self.fc0(x), approximate="tanh"))


class _Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.vt_num_attention_heads
        self.norm0 = _RMSNorm(cfg.vt_hidden_size, cfg.projector_ln_eps)
        self.norm1 = _RMSNorm(cfg.vt_hidden_size, cfg.projector_ln_eps)
        self.wqkv = _linear(cfg.vt_hidden_size, 3 * cfg.qkv_hidden_size)
        self.wo = _linear(cfg.qkv_hidden_size, cfg.vt_hidden_size)
        self.mlp = _MLP(cfg)

    def forward(self, x, phases):
        qkv = self.wqkv(self.norm0(x)).view(len(x), 3, self.heads, -1)
        q, k, v = qkv.unbind(1)
        q, k = _rotate(q, phases), _rotate(k, phases)
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None]
        )
        x = x + self.wo(out[0].transpose(0, 1).flatten(1))
        return x + self.mlp(self.norm1(x))


class _Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.head_dim = cfg.head_dim
        self.blocks = nn.ModuleList(_Block(cfg) for _ in range(cfg.vt_num_hidden_layers))
        self.final_layernorm = _RMSNorm(cfg.vt_hidden_size, cfg.projector_ln_eps)

    def forward(self, x, h, w):
        phases = _rope_2d(h, w, self.head_dim, x.device)
        # CUDA must honor the checkpoint's flash_attention_2 selection.
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION) if x.is_cuda else nullcontext():
            for block in self.blocks:
                x = block(x, phases)
        return self.final_layernorm(x)


class MoonViTV2Encoder(nn.Module):
    @preserve_module_shapes()
    def __init__(self, cfg: MoonViTV2Config):
        super().__init__()
        self.patch_size = cfg.patch_size
        self.patch_embed = _PatchEmbed(cfg)
        self.encoder = _Encoder(cfg)

    def forward(self, pixel_values, grid_thw):
        grids = _image_grids(pixel_values, grid_thw)
        if pixel_values.shape[-1] != self.patch_size:
            raise ValueError(f"Expected patch_size={self.patch_size}")
        merged = []
        offset = 0
        for _, h, w in grids:
            # Bidirectional attention is independent per image. For T=1
            # sd2_tpool reduces to a raster-ordered 2x2 spatial merge.
            x = self.patch_embed(pixel_values[offset:offset + h * w], h, w)
            x = self.encoder(x, h, w)
            x = x.view(h // 2, 2, w // 2, 2, -1).transpose(1, 2)
            merged.append(x.reshape(h * w // 4, 4, -1))
            offset += h * w
        return torch.cat(merged)


class PatchMergerV2(nn.Module):
    @preserve_module_shapes()
    def __init__(self, cfg: MoonViTV2Config):
        super().__init__()
        self.width = cfg.mm_hidden_size
        merged = 4 * self.width
        self.proj = nn.Sequential(
            _linear(merged, merged), nn.GELU(), _linear(merged, cfg.text_hidden_size)
        )
        self.post_norm = _RMSNorm(cfg.text_hidden_size, cfg.projector_ln_eps)

    def forward(self, x):
        if x.dtype != torch.bfloat16 or x.ndim != 3 or x.shape[1:] != (4, self.width):
            raise ValueError("Expected BF16 image features [tokens, 4, mm_hidden_size]")
        return self.post_norm(self.proj(x.flatten(1)))


class KimiK3VisionTower(nn.Module):
    """Use checkpoint names directly, including the two unprefixed roots."""

    def __init__(self, config: MoonViTV2Config | dict, *, device=None):
        super().__init__()
        if not isinstance(config, MoonViTV2Config):
            config = MoonViTV2Config.from_hf_dict(config)
        self.config = config
        with torch.device(device) if device is not None else nullcontext():
            self.vision_tower = MoonViTV2Encoder(config)
            self.mm_projector = PatchMergerV2(config)

    def load_hf_weights(self, weights, assign=False):
        # load_state_dict normally casts while copying. Reject the entire
        # mapping before mutating any parameter, including on the meta device.
        expected = self.state_dict()
        missing = expected.keys() - weights.keys()
        extra = weights.keys() - expected.keys()
        if missing or extra:
            raise ValueError(f"Vision weights: missing={sorted(missing)}, extra={sorted(extra)}")
        for name, param in expected.items():
            value = weights[name]
            if not isinstance(value, torch.Tensor) or value.dtype != torch.bfloat16:
                raise ValueError(f"{name}: expected BF16 tensor")
            if value.shape != param.shape:
                raise ValueError(f"{name}: expected shape {tuple(param.shape)}, got {tuple(value.shape)}")
            if not assign and param.is_meta and not value.is_meta:
                raise ValueError("Loading weights into a meta tower requires assign=True")
        # PyTorch records assign=True in an OrderedDict's _metadata. Pass a
        # plain mapping so a later copy from the same state cannot alias it.
        self.load_state_dict(dict(weights), strict=True, assign=assign)

    def forward(self, pixel_values, grid_thw):
        return self.mm_projector(self.vision_tower(pixel_values, grid_thw))


def _image_spans(payload, length, offset, expected_types, *, padded):
    """Intersect each whole image with this row's half-open prompt interval."""
    required = {"pixel_values", "grid_thw", "image_token_indices"}
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError("Expected pixel_values, grid_thw and image_token_indices")
    if payload.get("type", "image") != "image" or "video" in payload or "video_url" in payload:
        raise ValueError("Kimi-K3 prefill supports images only")
    pixels = payload["pixel_values"]
    grid = payload["grid_thw"]
    grids = _image_grids(pixels, grid)
    if pixels.device.type != "cpu":
        raise ValueError("Expected CPU pixel_values for Kimi-K3 prefill")
    indices = payload["image_token_indices"]
    if (not isinstance(indices, torch.Tensor) or indices.device.type != "cpu"
            or indices.dtype != torch.int64 or indices.shape != (len(pixels) // 4,)):
        raise ValueError("Expected a CPU int64 image_token_indices vector matching grid_thw")
    start = payload.get("token_start", 0)
    end = payload.get("token_end", length)
    if (("token_start" in payload) != ("token_end" in payload)
            or type(start) is not int or type(end) is not int
            or start < 0 or not 0 < end - start <= length
            or (not padded and end - start != length)):
        raise ValueError("token_start and token_end must delimit the prefill row")
    previous_end = patch = 0
    for image_id, (_, h, w) in enumerate(grids):
        count = h * w // 4
        # Read one start per image. Validate the rest in the CPU tensor
        # without building a Python list for every pad in a long prompt.
        positions = indices.narrow(0, patch // 4, count)
        first = int(positions[0])  # gpu-sync: allow validated CPU image offset
        stop = first + count
        if first < previous_end or (positions.diff() != 1).any():
            raise ValueError("image_token_indices must be ordered and contiguous within each image")
        if "token_end" not in payload and stop > length:
            raise ValueError("image_token_indices extend beyond the prompt")
        left, right = max(first, start), min(stop, end)
        if left < right:
            dst = slice(offset + left - start, offset + right - start)
            expected_types[dst] = image_id
            # Attention sees the entire image even for a partial prompt span.
            src = slice(left - first, right - first)
            yield pixels[patch:patch + h * w], grid[image_id:image_id + 1], src, dst
        previous_end = stop
        patch += h * w


def scatter_vision_embeddings(vision_tower, embeds, input_ids, token_types, lengths, payloads):
    """Replace only media pads in packed or right-padded prefill embeddings in place.

    Host prompt positions determine every slice. No GPU mask is materialized as
    a variable-length index tensor, including for partial or fully reused images.
    """
    if vision_tower is None:
        raise ValueError("Image prefill requires a loaded Kimi-K3 vision tower")
    if (not isinstance(input_ids, torch.Tensor) or not isinstance(embeds, torch.Tensor)
            or input_ids.ndim not in (1, 2) or input_ids.dtype not in (torch.int32, torch.int64)
            or input_ids.device != embeds.device or embeds.dtype != torch.bfloat16
            or (embeds.shape[:-1] != input_ids.shape and not (
                input_ids.ndim == 1 and embeds.shape[:-1] == (1, input_ids.numel())))):
        raise ValueError("Expected BF16 embeddings aligned with integer input_ids")
    if (not isinstance(token_types, torch.Tensor) or token_types.shape != input_ids.shape
            or token_types.dtype != torch.int64
            or token_types.device.type != "cpu" and token_types.device != input_ids.device):
        raise ValueError("Expected aligned int64 token_types on CPU or the input device")
    if isinstance(lengths, torch.Tensor):
        if (lengths.device.type != "cpu" or lengths.ndim != 1
                or lengths.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Image row lengths must be a CPU integer vector")
        lengths = tuple(map(int, lengths))
    if (not isinstance(payloads, (list, tuple)) or not isinstance(lengths, (list, tuple))
            or not lengths or len(payloads) != len(lengths)
            or any(type(n) is not int or n <= 0 for n in lengths)):
        raise ValueError("Expected one positive length and payload per prefill row")
    padded = input_ids.ndim == 2
    if padded:
        if len(lengths) != len(input_ids) or any(n > input_ids.shape[1] for n in lengths):
            raise ValueError("Image row lengths disagree with padded input_ids")
    elif sum(lengths) != input_ids.numel():
        raise ValueError("Image row lengths disagree with packed input_ids")

    expected = torch.full((input_ids.numel(),), -1, device="cpu", dtype=torch.int64)
    jobs = []
    offset = 0
    for length, payload in zip(lengths, payloads):
        if payload is not None:
            jobs.extend(_image_spans(payload, length, offset, expected, padded=padded))
        offset += input_ids.shape[1] if padded else length

    expected = expected.view(input_ids.shape).to(input_ids.device, non_blocking=True)
    types = token_types.to(input_ids.device, non_blocking=True)
    aligned = ((types == expected) & ((input_ids == MEDIA_PAD_ID) == (expected >= 0))).all()
    message = "Kimi-K3 media_pad and token_types disagree with image_token_indices"
    if aligned.is_cuda:
        torch._assert_async(aligned, message)
    elif not aligned:
        raise ValueError(message)

    flat = embeds.view(-1, embeds.shape[-1])
    for pixels, grid, src, dst in jobs:
        rows = vision_tower(pixels.to(embeds.device, non_blocking=True), grid)
        if (not isinstance(rows, torch.Tensor) or rows.shape != (len(pixels) // 4, flat.shape[-1])
                or rows.dtype != embeds.dtype or rows.device != embeds.device):
            raise ValueError("Projected image rows must match BF16 token embeddings and grid_thw")
        flat[dst].copy_(rows[src])
    return embeds
