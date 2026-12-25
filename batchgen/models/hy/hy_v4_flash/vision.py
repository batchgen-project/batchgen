"""HY4 Flash BF16 image and video tower. Grid metadata stays on the host."""

from dataclasses import dataclass, fields

import torch
from torch import nn
from torch.nn import functional as F

BF16 = torch.bfloat16


@dataclass(frozen=True)
class HyV4FlashVisionConfig:
    hidden_size: int = 1152
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    intermediate_size: int = 4304
    num_channels: int = 3
    patch_size: int = 16
    spatial_merge_size: int = 2
    out_hidden_size: int = 3072
    min_image_size: int = 512
    max_image_size: int = 2048
    video_min_image_size: int = 256
    video_max_image_size: int = 768
    video_spatial_compression: bool = False
    video_temporal_compression: bool = False
    img_max_token_num: int = 4096
    rms_norm_eps: float = 1e-5
    rope_2d_theta: float = 10000.0
    hidden_act: str = "gelu"
    interpolate_mode: str = "bilinear"

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not type(field.default) or value != field.default:
                raise ValueError(
                    f"Unsupported {field.name}={value!r}, expected {field.default}"
                )

    @classmethod
    def from_hf(cls, vision_config):
        if not isinstance(vision_config, dict):
            raise TypeError("expected vision_config dictionary")
        required = {f.name for f in fields(cls)}
        missing = required - vision_config.keys()
        if missing:
            raise ValueError(f"Missing vision_config fields: {sorted(missing)}")
        cfg = cls(**{key: vision_config[key] for key in required})
        # HF also carries packing and backend metadata.
        options = dict(
            model_type="hy_v4_flash",
            anyres_vit_max_image_size=cfg.max_image_size,
            resize_resolution=cfg.max_image_size,
            vision_full_attention=False,
            num_key_value_heads=cfg.num_attention_heads,
            text_hidden_size=cfg.out_hidden_size,
            add_patchemb_bias=True,
            perceive_pre_norm=True,
            perceive_post_norm=False,
            remove_prenorm=True,
            rope_2d_percent=1.0,
            spatial_patch_size=1,
            temporal_patch_size=1,
            projector_type="rmsnorm_mlp_adapter",
            cat_extra_token=0,
            max_vit_seq_len=(cfg.max_image_size // cfg.patch_size) ** 2,
            learnable_mlp_pooling_size=0,
            attention_dropout=0.0,
            hidden_dropout=0.0,
        )
        metadata = {
            "attention_backend",
            "packed_seq_alignment",
            "bias_activation_fusion",
        }
        unknown = vision_config.keys() - required - options.keys() - metadata
        if unknown:
            raise ValueError(f"Unknown vision_config fields: {sorted(unknown)}")
        for key, expected in options.items():
            if key in vision_config and vision_config[key] != expected:
                raise ValueError(f"Unsupported {key}={vision_config[key]!r}")
        return cfg


def media_grids(grid_thw, config):
    """Normalize host-side THW patch counts, including legacy HW images."""
    if isinstance(grid_thw, torch.Tensor):
        if (
            grid_thw.device.type != "cpu"
            or grid_thw.ndim != 2
            or grid_thw.shape[1] not in (2, 3)
            or grid_thw.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Expected CPU integer [media, 2 or 3] grid")
        grid_thw = grid_thw.tolist()
    grids = []
    for row in grid_thw:
        if (
            len(row) not in (2, 3)
            or any(type(v) is not int for v in row)
            or (len(row) == 3 and row[0] < 1)
        ):
            raise ValueError(f"Expected image HW or media THW, got {row}")
        h, w = row[-2:]
        if any(
            v <= 0
            or v % config.spatial_merge_size
            or v * config.patch_size > config.max_image_size
            for v in (h, w)
        ):
            raise ValueError(f"Invalid patch grid {row}")
        grids.append((row[0] if len(row) == 3 else 1, h, w))
    return grids


def image_grids(grid_thw, config):
    """Accept HW and singleton THW for image-only callers."""
    grids = media_grids(grid_thw, config)
    if any(t != 1 for t, _, _ in grids):
        raise ValueError("Expected image HW or 1HW")
    return [(h, w) for _, h, w in grids]


class HyV4FlashVisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        p = config.patch_size
        self.edge = config.max_image_size // p
        self.patch_embedding = nn.Conv2d(
            config.num_channels, config.hidden_size, p, p, dtype=BF16
        )
        self.position_embedding = nn.Embedding(
            self.edge**2 + 1, config.hidden_size, dtype=BF16
        )

    def interpolate_pos_encoding(self, h, w):
        # Slot zero is CLS. The reference's 0.1 offset changes sampling locations.
        grid = self.position_embedding.weight[1:].view(
            1, self.edge, self.edge, -1
        )
        pos = F.interpolate(
            grid.permute(0, 3, 1, 2).float(),
            scale_factor=((h + 0.1) / self.edge, (w + 0.1) / self.edge),
            mode=self.config.interpolate_mode,
            align_corners=False,
        )
        return pos.flatten(2).transpose(1, 2).to(BF16)

    def forward(self, pixels, h, w):
        p, c = self.config.patch_size, self.config.num_channels
        if pixels.dtype != BF16:
            raise TypeError("Expected bfloat16 pixel_values")
        if pixels.shape == (h * w, c * p * p):
            x = self.patch_embedding(pixels.reshape(-1, c, p, p)).reshape(
                1, h * w, -1
            )
        elif pixels.shape == (c, h * p, w * p):
            x = (
                self.patch_embedding(pixels.unsqueeze(0))
                .flatten(2)
                .transpose(1, 2)
            )
        else:
            raise ValueError(
                f"pixel_values {pixels.shape} incompatible with grid {(h, w)}"
            )
        return x + self.interpolate_pos_encoding(h, w)


def _rope_2d(config, h, w, device):
    dim = config.hidden_size // config.num_attention_heads
    inv = 1.0 / (
        config.rope_2d_theta
        ** (torch.arange(0, dim, 4, device=device, dtype=torch.float32) / dim)
    )
    coords = torch.meshgrid(
        torch.arange(h, device=device),
        torch.arange(w, device=device),
        indexing="ij",
    )
    angles = torch.cat(
        [axis.reshape(-1, 1).float() * inv for axis in coords], dim=-1
    )
    return angles.cos(), angles.sin()


def _rotate(x, rope):
    cos, sin = rope
    even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return (
        torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1)
        .flatten(-2)
        .to(BF16)
    )


class _Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        self.heads = config.num_attention_heads
        self.q_proj = nn.Linear(d, d, dtype=BF16)
        self.k_proj = nn.Linear(d, d, dtype=BF16)
        self.v_proj = nn.Linear(d, d, dtype=BF16)
        self.o_proj = nn.Linear(d, d, dtype=BF16)

    def forward(self, x, rope):
        q, k, v = (
            proj(x).unflatten(-1, (self.heads, -1)).transpose(1, 2)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        if rope is not None:
            q, k = _rotate(q, rope), _rotate(k, rope)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.o_proj(y.transpose(1, 2).flatten(2))


class _MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, m = config.hidden_size, config.intermediate_size
        self.dense_h_to_4h = nn.Linear(d, m, dtype=BF16)
        self.dense_4h_to_h = nn.Linear(m, d, dtype=BF16)

    def forward(self, x):
        return self.dense_4h_to_h(F.gelu(self.dense_h_to_4h(x)))


class _Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=BF16
        )
        self.self_attn = _Attention(config)
        self.post_attention_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=BF16
        )
        self.mlp = _MLP(config)

    def forward(self, x, rope):
        x = x + self.self_attn(self.input_layernorm(x), rope)
        return x + self.mlp(self.post_attention_layernorm(x))


class HyV4FlashPerceiveProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, s, out = (
            config.hidden_size,
            config.spatial_merge_size,
            config.out_hidden_size,
        )
        self.norm = nn.RMSNorm(d, eps=config.rms_norm_eps, dtype=BF16)
        self.proj = nn.Sequential(
            nn.Conv2d(d, d * s * s, s, s, dtype=BF16),
            nn.GELU(),
            nn.Conv2d(d * s * s, out, 1, dtype=BF16),
        )
        self.image_newline = nn.Parameter(
            torch.randn(out, dtype=BF16) * out**-0.5
        )

    def forward(self, x, h, w):
        if x.dtype != BF16 or x.shape != (1, h * w, self.norm.weight.numel()):
            raise ValueError("Expected bfloat16 [1, H*W, hidden_size]")
        y = x.float()
        y = (
            y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.norm.eps)
        ).to(BF16) * self.norm.weight
        y = self.proj(y.reshape(1, h, w, -1).permute(0, 3, 1, 2)).permute(
            0, 2, 3, 1
        )
        return torch.cat(
            (y, self.image_newline.expand(1, y.size(1), 1, -1)), dim=2
        ).flatten(0, 2)


class HyV4FlashVisionEncoder(nn.Module):
    """One attention sequence per frame. Transformers PR 50903 omits visual
    rotation despite rope_2d_percent=1. Enable use_2d_rope only for comparison.
    """

    def __init__(self, config, *, use_2d_rope=False):
        super().__init__()
        self.config = config
        self.use_2d_rope = use_2d_rope
        self.embeddings = HyV4FlashVisionEmbeddings(config)
        self.layers = nn.ModuleList(
            _Block(config) for _ in range(config.num_hidden_layers)
        )
        self.perceive = HyV4FlashPerceiveProjector(config)

    def load_hf_weights(self, weights):
        """Accept exactly the vit.* subset. Validate before mutating any tensor."""
        expected = {"vit." + k: v for k, v in self.state_dict().items()}
        missing, extra = (
            expected.keys() - weights.keys(),
            weights.keys() - expected.keys(),
        )
        if missing or extra:
            raise ValueError(
                f"Missing {sorted(missing)}, unexpected {sorted(extra)}"
            )
        for key, tensor in weights.items():
            if tensor.dtype != BF16 or tensor.shape != expected[key].shape:
                raise ValueError(
                    f"{key}: expected bfloat16 {expected[key].shape}, got {tensor.dtype} {tensor.shape}"
                )
        return self.load_state_dict(
            {k.removeprefix("vit."): v for k, v in weights.items()}, strict=True
        )

    def forward(self, pixel_values, grid_thw=None, *, image_grid_hw=None):
        if (grid_thw is None) == (image_grid_hw is None):
            raise ValueError("Supply exactly one of grid_thw or image_grid_hw")
        if grid_thw is not None:
            media = media_grids(grid_thw, self.config)
        else:
            media = [(1, h, w) for h, w in image_grids(image_grid_hw, self.config)]
        if not media:
            raise ValueError("Expected at least one frame")
        packed = isinstance(pixel_values, torch.Tensor) and pixel_values.ndim == 2
        if packed:
            if sum(t * h * w for t, h, w in media) != len(pixel_values):
                raise ValueError("Packed patch count disagrees with grid")
        elif isinstance(pixel_values, torch.Tensor) and pixel_values.ndim != 4:
            raise ValueError("Expected BCHW or packed patches")
        elif len(pixel_values) != sum(t for t, _, _ in media):
            raise ValueError("Frame count disagrees with grid")
        outputs = []
        offset = 0
        frames = ((h, w) for t, h, w in media for _ in range(t))
        for h, w in frames:
            if packed:
                pixels = pixel_values[offset : offset + h * w]
                offset += h * w
            else:
                pixels = pixel_values[offset]
                offset += 1
            x = self.embeddings(pixels, h, w)
            rope = (
                _rope_2d(self.config, h, w, x.device)
                if self.use_2d_rope
                else None
            )
            for layer in self.layers:
                x = layer(x, rope)
            outputs.append(self.perceive(x, h, w))
        return torch.cat(outputs)
