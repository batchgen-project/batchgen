# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0

"""CPU image intake and NaViT patch layout for Kimi-K3 and Kimi-K3.1."""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import math
import struct

import numpy as np
import torch
from PIL import Image

from .config import K3_DEFAULT_MEDIA_PLACEHOLDER_TOKEN_ID

# Restrict Pillow to in-memory raster decoders. In particular a data URI must
# never select a document decoder that can launch an external interpreter.
_FORMATS = {
    "image/png": "PNG",
    "image/jpeg": "JPEG",
    "image/jpg": "JPEG",
    "image/webp": "WEBP",
    "image/gif": "GIF",
    "image/bmp": "BMP",
    "image/tiff": "TIFF",
}


def _rgb(image: Image.Image) -> Image.Image:
    if getattr(image, "n_frames", 1) != 1:
        raise ValueError("Kimi-K3 supports only single-frame images")
    if image.mode == "RGB":
        image.load()  # Finish decoding before the BytesIO context closes.
        return image
    return image.convert("RGB")


class KimiK3ImageProcessor:
    """Prepare inline images in prompt order. All returned tensors stay on CPU."""

    patch_size = 14
    merge_kernel_size = (2, 2)
    in_patch_limit = 16384
    patch_limit_on_one_side = 512

    @staticmethod
    def load_image(source) -> Image.Image:
        """Decode a PIL image, an inline data URI or its chat content part."""
        if isinstance(source, dict):
            kind = source.get("type")
            if kind not in ("image", "image_url"):
                raise ValueError(f"Unsupported Kimi-K3 media type: {kind!r}")
            source = source.get(kind)
            if isinstance(source, dict):
                source = source.get("url")
        if isinstance(source, Image.Image):
            return _rgb(source)
        if not isinstance(source, str) or not source.startswith("data:image/"):
            raise ValueError("Kimi-K3 images require PIL or an inline data:image/...;base64 URI")
        header, separator, encoded = source.partition(";base64,")
        fmt = _FORMATS.get(header[5:])
        if not separator or not fmt or not encoded:
            raise ValueError("Invalid or unsupported inline image data URI")
        try:
            content = base64.b64decode(encoded, validate=True)
            with Image.open(io.BytesIO(content), formats=(fmt,)) as image:
                return _rgb(image)
        except (binascii.Error, OSError, Image.DecompressionBombError) as exc:
            raise ValueError("Invalid inline image data") from exc

    @classmethod
    def _resize(cls, w: int, h: int) -> tuple[int, int, int, int]:
        """Return scaled width/height and padded patch-grid width/height."""
        if any(type(side) is not int or side <= 0 for side in (w, h)):
            raise ValueError("Image dimensions must be positive integers")
        p = cls.patch_size
        limit = cls.patch_limit_on_one_side * p
        # NaViT budgets the unpadded input using whole patches. Pad only
        # after scaling, to a multiple of the spatial merge on each axis.
        patches = max(1, w // p) * max(1, h // p)
        scale = min(1.0, math.sqrt(cls.in_patch_limit / patches), limit / w, limit / h)
        w, h = max(1, int(w * scale)), max(1, int(h * scale))
        mh, mw = cls.merge_kernel_size
        return w, h, math.ceil(w / (p * mw)) * mw, math.ceil(h / (p * mh)) * mh

    @classmethod
    def make_image_prompt(cls, w: int, h: int) -> str:
        """Reserve exactly one media pad per merged patch group."""
        _, _, gw, gh = cls._resize(w, h)
        count = gh * gw // math.prod(cls.merge_kernel_size)
        return "<|media_begin|>image<|media_content|>" + "<|media_pad|>" * count + "<|media_end|>"

    def preprocess(self, images, *, input_ids=None, return_tensors="pt") -> dict:
        """Patchify images and align their rows with the expanded prompt.

        Without input_ids the indices address the concatenated visual rows
        alone. With input_ids they address the entire unpadded chat prompt.
        """
        if return_tensors != "pt":
            raise ValueError("Kimi-K3 image processing requires PyTorch tensors")
        if not isinstance(images, (list, tuple)):
            images = [images]
        if not images:
            raise ValueError("Expected at least one image")
        patches, grids, digests, owners = [], [], [], []
        p = self.patch_size
        for index, source in enumerate(images):
            image = self.load_image(source)
            w, h, gw, gh = self._resize(*image.size)
            # Hash the decoded RGB geometry and bytes, independent of transport.
            digest = hashlib.sha256(struct.pack(">QQ", *image.size))
            digest.update(image.tobytes())
            digests.append(digest.hexdigest())
            rgb = image.resize((w, h), Image.Resampling.BICUBIC)
            padded = np.zeros((gh * p, gw * p, 3), dtype=np.float32)
            padded[:h, :w] = np.asarray(rgb)
            # Normalize RGB with mean and standard deviation 0.5, including
            # the zero-filled bottom and right margins, before raster patchify.
            padded /= 255.0
            padded -= 0.5
            padded *= 2.0
            raster = padded.reshape(gh, p, gw, p, 3).transpose(0, 2, 4, 1, 3)
            patches.append(torch.from_numpy(raster.reshape(-1, 3, p, p)).to(torch.bfloat16))
            grids.append((1, gh, gw))
            owners.extend([index] * (gh * gw // math.prod(self.merge_kernel_size)))

        types = torch.tensor(owners, dtype=torch.long, device="cpu")
        if input_ids is None:
            indices = torch.arange(len(owners), device="cpu")
        else:
            ids = input_ids if torch.is_tensor(input_ids) else torch.as_tensor(input_ids, device="cpu")
            if ids.device.type != "cpu" or ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("Expected flat CPU integer input_ids")
            indices = (ids == K3_DEFAULT_MEDIA_PLACEHOLDER_TOKEN_ID).nonzero().flatten()
            if indices.numel() != len(owners):
                raise ValueError("Kimi-K3 media_pad count does not match the image grids")
            types = torch.full_like(ids, -1, dtype=torch.long).index_copy_(0, indices, types)
        return {
            "pixel_values": torch.cat(patches),
            "grid_thw": torch.tensor(grids, dtype=torch.long, device="cpu"),
            "image_digests": tuple(digests),
            "image_token_indices": indices,
            "token_types": types,
        }

    __call__ = preprocess
