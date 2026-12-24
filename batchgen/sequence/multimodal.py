"""Content identity for host media, radix planning and persistent KV storage."""

import hashlib
import math
import struct
from dataclasses import fields, is_dataclass

import torch


def is_image_payload(inputs):
    return isinstance(inputs, dict) and "pixel_values" in inputs and "grid_thw" in inputs


def _update(digest, value):
    """Length-frame each value, including nested processor-specific metadata."""
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise ValueError("multimodal prefix identity requires CPU tensors")
        digest.update(b"T")
        _update(digest, (str(value.dtype), tuple(value.shape)))
        raw = value.detach().contiguous().reshape(-1).view(torch.uint8)
        digest.update(memoryview(raw.numpy()))
    elif is_dataclass(value):
        _update(
            digest,
            {field.name: getattr(value, field.name) for field in fields(value)},
        )
    elif isinstance(value, dict):
        digest.update(b"D")
        _update(digest, sorted(value.items()))
    elif isinstance(value, (tuple, list)):
        digest.update(b"L" + struct.pack("<Q", len(value)))
        for item in value:
            _update(digest, item)
    elif value is None or isinstance(value, (str, bytes, int, float)):
        data = repr(value).encode()
        digest.update(b"S" + struct.pack("<Q", len(data)) + data)
    else:
        raise ValueError(
            f"Unsupported multimodal metadata type {type(value).__name__}"
        )


def media_identity(multimodal_inputs, token_types=None) -> str | None:
    """Bind processor outputs, sampling parameters and token placement in order."""
    inputs = multimodal_inputs
    if inputs is None or isinstance(inputs, (dict, list, tuple)) and not inputs:
        return None
    if isinstance(inputs, dict):
        pixels = inputs.get("pixel_values")
        grids = inputs.get("grid_thw")
        if pixels is None and not any(
            inputs.get(k) is not None and len(inputs[k])
            for k in (
                "images",
                "videos",
                "image_digests",
                "video_digests",
                "source_digests",
            )
        ):
            return None
        if pixels is not None and (
            not isinstance(pixels, torch.Tensor) or pixels.device.type != "cpu"
        ):
            raise ValueError("pixel_values must be a CPU tensor")
        if pixels is not None and grids is not None:
            grids = torch.as_tensor(grids)
            if grids.device.type != "cpu":
                raise ValueError("grid_thw must be on CPU")
            if (
                grids.dtype not in (torch.int32, torch.int64)
                or grids.ndim != 2
                or grids.shape[1] != 3
                or not len(grids)
                or (grids <= 0).any()
            ):
                raise ValueError("expected positive grid_thw triples")
            # The ordered grids uniquely delimit contiguous patch slices. Hash
            # their entire buffer once, without making a copy per media item.
            rows = (
                sum(math.prod(row) for row in grids.tolist())
                if pixels.ndim == 2
                else len(grids)
            )
            if pixels.ndim not in (2, 4, 5) or pixels.shape[0] != rows:
                raise ValueError("pixel_values do not match grid_thw")
    digest = hashlib.sha256(b"multimodal-v2")
    _update(digest, (inputs, token_types))
    return digest.hexdigest()


image_identity = media_identity


def digest_bytes(seq):
    identity = getattr(seq, "media_digest", None) or getattr(
        seq, "image_digest", None
    )
    return bytes.fromhex(identity) if isinstance(identity, str) else identity


def prefix_namespace(seq, base):
    identity = digest_bytes(seq)
    if identity is None:
        return base
    return struct.unpack(
        "<4Q", hashlib.sha256(struct.pack("<4Q", *base) + identity).digest()
    )


def planning_tokens(seq, tokens):
    """Tag only the Python radix root. Model inputs keep their original IDs."""
    identity = digest_bytes(seq)
    if identity is None or not tokens:
        return tokens
    tagged = list(tokens)
    tagged[0] = -1 - ((int.from_bytes(identity, "big") << 64) | int(tokens[0]))
    return tagged
