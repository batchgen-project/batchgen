from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from batchgen.runtime.utils import preserve_module_shapes

MODULE_CONTRACT = {
    "purpose": "Encode patch grids and scatter aligned image spans into text.",
    "state_lifetime": "phase",
    "owned_mutable_state": (
        "DeepSeekV41VisionTower.blocks",
        "DeepSeekV41Aligner.w1",
        "DeepSeekV41Aligner.w2",
    ),
    "allowed_collaborators": ("batchgen.runtime.utils",),
}

IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)
IMAGE_TOKEN_ID = 129264


@dataclass(frozen=True)
class VisionConfig:
    vision_patch_size: int = 14
    vision_dim: int = 1024
    vision_n_heads: int = 16
    vision_inter_dim: int = 2816
    vision_n_layers: int = 32
    vision_rope_theta: float = 10000.0
    vision_downsample_ratio: int = 3
    dim: int = 5120
    dtype: torch.dtype = torch.bfloat16


def get_vision_cos_sin(n_h: int, n_w: int, dim: int, theta: float, device=None):
    inv_freq = 1.0 / (
        theta
        ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    )
    hpos = torch.arange(n_h, device=device).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w, device=device).unsqueeze(0).expand(n_h, n_w)
    freqs = (
        torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    )
    freqs = freqs.flatten(1)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)


def apply_rotary(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    dtype = x.dtype
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(
        dtype
    )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight * x).to(dtype)


class PatchEmbed(nn.Module):
    def __init__(self, args: VisionConfig):
        super().__init__()
        self.proj = nn.Linear(
            3 * args.vision_patch_size**2, args.vision_dim, dtype=args.dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.flatten(1))


class Attention(nn.Module):
    def __init__(self, args: VisionConfig):
        super().__init__()
        self.n_heads = args.vision_n_heads
        self.head_dim = args.vision_dim // args.vision_n_heads
        self.wqkv = nn.Linear(
            args.vision_dim, 3 * args.vision_dim, dtype=args.dtype
        )
        self.wo = nn.Linear(args.vision_dim, args.vision_dim, dtype=args.dtype)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        n = x.size(0)
        q, k, v = (
            t.view(n, self.n_heads, self.head_dim)
            for t in self.wqkv(x).chunk(3, dim=-1)
        )
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        o = F.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        )
        return self.wo(o.transpose(0, 1).reshape(n, -1))


class MLP(nn.Module):
    def __init__(self, args: VisionConfig):
        super().__init__()
        self.w1 = nn.Linear(
            args.vision_dim,
            2 * args.vision_inter_dim,
            bias=False,
            dtype=args.dtype,
        )
        self.w2 = nn.Linear(
            args.vision_inter_dim, args.vision_dim, bias=False, dtype=args.dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, args: VisionConfig):
        super().__init__()
        self.norm1 = RMSNorm(args.vision_dim)
        self.attn = Attention(args)
        self.norm2 = RMSNorm(args.vision_dim)
        self.mlp = MLP(args)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class DeepSeekV41VisionTower(nn.Module):
    """DeepSeek ViT: full bidirectional attention over one image with 2D RoPE."""

    @preserve_module_shapes()
    def __init__(self, args: VisionConfig = VisionConfig()):
        super().__init__()
        if args.vision_dim % (4 * args.vision_n_heads):
            raise ValueError(
                "2D rotary heads require a multiple of four channels"
            )
        self.rope_dim = args.vision_dim // args.vision_n_heads // 2
        self.rope_theta = args.vision_rope_theta
        self.patch_embed = PatchEmbed(args)
        self.blocks = nn.ModuleList(
            [Block(args) for _ in range(args.vision_n_layers)]
        )
        self.norm = RMSNorm(args.vision_dim)

    def forward(
        self, patches: torch.Tensor, n_h: int, n_w: int
    ) -> torch.Tensor:
        if patches.size(0) != n_h * n_w:
            raise ValueError("patch count differs from grid size")
        x = self.patch_embed(patches)
        cos, sin = get_vision_cos_sin(
            n_h, n_w, self.rope_dim, self.rope_theta, x.device
        )
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)


class DeepSeekV41Aligner(nn.Module):
    @preserve_module_shapes()
    def __init__(self, args: VisionConfig = VisionConfig()):
        super().__init__()
        self.downsample_ratio = args.vision_downsample_ratio
        in_dim = args.vision_dim * self.downsample_ratio**2
        self.w1 = nn.Linear(in_dim, args.dim, dtype=args.dtype)
        self.w2 = nn.Linear(args.dim, args.dim, dtype=args.dtype)

    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        r = self.downsample_ratio
        x = x.view(n_h, n_w, -1).permute(2, 0, 1)
        x = F.pad(x, (0, -n_w % r, 0, -n_h % r))
        x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)
        return self.w2(F.gelu(self.w1(x)))


def merge_image_embeddings(
    images, h, *, encode_image, image_start, image_end, image_newline
):
    """Update h in place. Each sample supplies spans with start, types and patch grid."""
    if len(images) != len(h):
        raise ValueError("image list must match batch")
    for i, sample in enumerate(images):
        for img in sample or ():
            types = img.types.to(h.device)
            span = h[i, img.start : img.start + types.numel()]
            rows = encode_image(
                img.patches.to(h.device), img.n_vit_h, img.n_vit_w
            )
            if types.ndim != 1:
                raise ValueError("expected a vector of image token types")
            torch._assert_async(
                ((types >= IMAGE_START) & (types <= IMAGE_END)).all(),
                "unknown image token type",
            )
            if (
                img.start < 0
                or len(span) != len(types)
                or rows.ndim != 2
                or not len(rows)
                or rows.size(1) != h.size(-1)
            ):
                raise ValueError("invalid image span or aligner grid")
            # A variable-size nonzero on CUDA would synchronize each image.
            patches = types == IMAGE
            if types.device.type == "cpu" and patches.sum() != len(rows):
                raise ValueError("invalid image span or aligner grid")
            torch._assert_async(patches.sum() == len(rows), "invalid image patch count")
            indices = (patches.long().cumsum(0) - 1).clamp(0, len(rows) - 1)
            merged = rows.to(h).index_select(0, indices)
            for kind, embedding in (
                (IMAGE_START, image_start),
                (IMAGE_END, image_end),
                (IMAGE_NEW_LINE, image_newline),
            ):
                merged = torch.where((types == kind)[:, None], embedding.to(h), merged)
            span.copy_(merged)
    return h
