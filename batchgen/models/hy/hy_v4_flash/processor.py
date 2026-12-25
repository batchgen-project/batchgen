"""Image preprocessing and prompt positions for HY4 Flash, independent of serving."""

import base64
import hashlib
import io
import math
import struct

import numpy as np
import torch
from PIL import Image

from .vision import HyV4FlashVisionConfig, image_grids

IMAGE_START, IMAGE_END, IMAGE_TOKEN, IMAGE_NEWLINE = (
    120118,
    120119,
    120120,
    120121,
)
THETA = {
    "sliding_attention": 1e4,
    "deepseek_sparse_attention": 1e7,
    "compressed_indexer": 1e7,
}


def message_images(messages):
    """Read inline images in template order without opening paths or network URLs."""
    for message in messages:
        parts = message.get("content")
        if not isinstance(parts, list):
            continue
        for part in parts:
            kind = part["type"]
            if kind == "text":
                continue
            if kind not in ("image", "image_url") or message["role"] == "system":
                raise ValueError("Unsupported multimodal content")
            data = part["image_url"]["url"] if kind == "image_url" else part["image"]
            if isinstance(data, Image.Image):
                yield data
                continue
            if isinstance(data, str):
                if data.startswith("data:image/"):
                    header, _, data = data.partition(",")
                    if not header.endswith(";base64"):
                        raise ValueError("Expected a base64 image data URL")
                elif kind == "image_url":
                    raise ValueError("Only inline image data URLs are supported")
                data = base64.b64decode(data, validate=True)
            if not isinstance(data, bytes):
                raise ValueError("Expected PIL, encoded bytes or base64 image data")
            try:
                with Image.open(io.BytesIO(data)) as image:
                    yield image.convert("RGB")
            except (OSError, Image.DecompressionBombError) as exc:
                raise ValueError("Invalid inline image") from exc


def _ids(input_ids):
    if isinstance(input_ids, torch.Tensor):
        if (
            input_ids.device.type != "cpu"
            or input_ids.ndim != 1
            or input_ids.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Expected one CPU integer token sequence")
        input_ids = input_ids.tolist()
    ids = list(input_ids)
    if any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Expected nonnegative integer token IDs")
    return ids


def compute_mrope_positions(
    input_ids, grid_thw=(), config=None
):
    """Return CPU [T,H,W] positions and the offset to add to physical decode positions."""
    if config is None:
        config = HyV4FlashVisionConfig()
    ids = _ids(input_ids)
    grids = image_grids(grid_thw, config)
    pos = torch.empty((3, len(ids)), dtype=torch.long)
    cursor = base = image = 0
    while cursor < len(ids):
        if ids[cursor] == IMAGE_TOKEN:
            if (
                image >= len(grids)
                or not cursor
                or ids[cursor - 1] != IMAGE_START
            ):
                raise ValueError("Unexpected image token")
            h, w = grids[image]
            rows, cols = (
                h // config.spatial_merge_size,
                w // config.spatial_merge_size + 1,
            )
            end = cursor + rows * cols
            if (
                end >= len(ids)
                or ids[end] != IMAGE_END
                or ids[cursor:end] != [IMAGE_TOKEN] * (rows * cols)
            ):
                raise ValueError(
                    "Image token count or delimiter disagrees with grid"
                )
            offsets = torch.arange(rows * cols)
            pos[0, cursor:end] = base
            pos[1, cursor:end] = base + offsets // cols
            pos[2, cursor:end] = base + offsets % cols
            base += max(rows, cols)
            cursor = end
            image += 1
        else:
            start = cursor
            while cursor < len(ids) and ids[cursor] != IMAGE_TOKEN:
                token = ids[cursor]
                if (
                    (
                        token == IMAGE_START
                        and ids[cursor + 1 : cursor + 2] != [IMAGE_TOKEN]
                    )
                    or (
                        token == IMAGE_END
                        and (not cursor or ids[cursor - 1] != IMAGE_TOKEN)
                    )
                    or token == IMAGE_NEWLINE
                ):
                    raise ValueError("Malformed image delimiter")
                cursor += 1
            pos[:, start:cursor] = torch.arange(base, base + cursor - start)
            base += cursor - start
    if image != len(grids):
        raise ValueError("Unused image grid")
    return pos, base - len(ids)


def mrope_cos_sin(positions, layer_type, *, mrope_section=(12, 10, 10)):
    """FP32 [length,32], one frequency per adjacent pair, as in BatchGen.
    Start with T and replace offsets 1 and 2 every third pair for H and W.
    Thus (T,H,W)*10 + T,T. Indexer keys use positions of group starts.
    """
    if (
        positions.ndim != 2
        or positions.shape[0] != 3
        or positions.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Expected integer positions [3, length]")
    if tuple(mrope_section) != (12, 10, 10) or layer_type not in THETA:
        raise ValueError("Unsupported MRoPE section or layer type")
    pairs = sum(mrope_section)
    inv = 1.0 / (
        THETA[layer_type]
        ** (
            torch.arange(pairs, device=positions.device, dtype=torch.float32)
            / pairs
        )
    )
    angles = positions[0, :, None].float() * inv
    for axis in (1, 2):
        indices = slice(axis, 3 * mrope_section[axis], 3)
        angles[:, indices] = positions[axis, :, None].float() * inv[indices]
    return angles.cos(), angles.sin()


class HYV4FlashProcessor:
    """Consumes tokenized template output and PIL images in placeholder order."""

    def __init__(self, config=None, processor_config=None):
        if config is None:
            config = HyV4FlashVisionConfig()
        self.config = config
        # Published processor_config.json image_processor defaults.
        opts = (
            {}
            if processor_config is None
            else processor_config["image_processor"]
        )
        for key, value in dict(
            patch_size=config.patch_size,
            merge_size=config.spatial_merge_size,
            resample=Image.Resampling.LANCZOS,
            do_normalize=True,
            do_rescale=True,
            do_resize=True,
            do_convert_rgb=True,
        ).items():
            if opts.get(key, value) != value:
                raise ValueError(f"Unsupported {key}")
        self.mean = torch.tensor(
            opts.get("image_mean", [0.5] * 3), dtype=torch.float32
        )
        self.std = torch.tensor(
            opts.get("image_std", [0.5] * 3), dtype=torch.float32
        )
        self.scale = opts.get("rescale_factor", 1 / 255)
        if (
            any(
                t.shape != (3,) or not torch.isfinite(t).all()
                for t in (self.mean, self.std)
            )
            or (self.std <= 0).any()
            or not math.isfinite(self.scale)
            or self.scale <= 0
        ):
            raise ValueError("Invalid RGB normalization")

    def smart_resize(self, h, w):
        c = self.config
        if min(h, w) <= 0:
            raise ValueError("Invalid image dimensions")
        unit = c.patch_size * c.spatial_merge_size
        lo, hi = c.min_image_size // unit, c.max_image_size // unit
        # Enforce both edge bounds, clipping extreme aspect ratios. Count
        # the extra newline column against the prompt budget as well.
        factor = min(hi / max(h, w), max(lo / min(h, w), 1 / unit))
        rows, cols = [max(lo, min(hi, round(v * factor))) for v in (h, w)]
        while rows * (cols + 1) > c.img_max_token_num:
            if rows >= cols:
                rows -= 1
            else:
                cols -= 1
        return rows * unit, cols * unit

    def preprocess(self, image):
        rgb = image.convert("RGB")
        digest = hashlib.sha256(
            struct.pack(">II", *rgb.size) + rgb.tobytes()
        ).hexdigest()
        h, w = self.smart_resize(rgb.height, rgb.width)
        rgb = rgb.resize((w, h), Image.Resampling.LANCZOS)
        x = (
            torch.from_numpy(np.array(rgb)).float() * self.scale - self.mean
        ) / self.std
        p = self.config.patch_size
        gh, gw = h // p, w // p
        patches = (
            x.reshape(gh, p, gw, p, 3)
            .permute(0, 2, 4, 1, 3)
            .reshape(gh * gw, -1)
        )
        return patches.bfloat16(), (1, gh, gw), digest

    def serving_inputs(self, input_ids, images):
        """Adapt the processor's binary image mask to per-request image indices."""
        inputs = self(input_ids, images)
        ids = inputs["input_ids"]
        mask = inputs["token_types"].bool()
        inputs["image_token_indices"] = mask.nonzero().flatten()
        inputs["token_types"] = (ids == IMAGE_START).cumsum(0).sub_(1).masked_fill_(~mask, -1)
        # The scheduler includes mrope_delta in its prefix identity.
        inputs["mrope_delta"] = inputs["mrope_position_delta"]
        return inputs

    def __call__(self, input_ids, images=()):
        ids = _ids(input_ids)
        if ids.count(IMAGE_TOKEN) != len(images):
            raise ValueError("Image count disagrees with placeholders")
        expanded, patches, grids, digests = [], [], [], []
        merge = self.config.spatial_merge_size
        for i, token in enumerate(ids):
            if token != IMAGE_TOKEN:
                expanded.append(token)
                continue
            if not i or ids[i - 1 : i + 2] != [
                IMAGE_START,
                IMAGE_TOKEN,
                IMAGE_END,
            ]:
                raise ValueError("Expected template image placeholder")
            pixels, grid, digest = self.preprocess(images[len(grids)])
            patches.append(pixels)
            grids.append(grid)
            digests.append(digest)
            _, h, w = grid
            expanded.extend([IMAGE_TOKEN] * ((h // merge) * (w // merge + 1)))
        positions, delta = compute_mrope_positions(expanded, grids, self.config)
        tokens = torch.tensor(expanded, dtype=torch.long)
        return dict(
            input_ids=tokens,
            token_types=(tokens == IMAGE_TOKEN).long(),
            pixel_values=torch.cat(patches)
            if patches
            else torch.empty(
                (0, self.config.num_channels * self.config.patch_size**2),
                dtype=torch.bfloat16,
            ),
            grid_thw=torch.tensor(grids, dtype=torch.long).reshape(-1, 3),
            image_digests=digests,
            position_ids=positions,
            mrope_position_delta=delta,
        )
