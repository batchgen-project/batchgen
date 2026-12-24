"""Host image identity for prefix planning and persistent KV namespaces."""
import hashlib
import struct

import torch


def _update_tensor(digest, tensor):
    if tensor.device.type != "cpu":
        raise ValueError("multimodal prefix identity requires host tensors")
    digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
    # NumPy has no native bfloat16. View the storage without numeric conversion.
    digest.update(memoryview(tensor.contiguous().reshape(-1).view(torch.uint8).numpy()))


def is_image_payload(inputs):
    return isinstance(inputs, dict) and "pixel_values" in inputs and "grid_thw" in inputs


def image_identity(inputs, token_types):
    """Hash ordered per-image pixels and grids, including positional semantics."""
    pixels, grids = inputs["pixel_values"], inputs["grid_thw"]
    if pixels.shape[0] == len(grids):
        images = pixels.unbind()
    else:
        images = pixels.split(grids.prod(dim=1).tolist())
    digest = hashlib.sha256(b"multimodal-v1")
    for image, grid in zip(images, grids):
        part = hashlib.sha256()
        _update_tensor(part, image)
        _update_tensor(part, grid)
        digest.update(part.digest())
    _update_tensor(digest, token_types)
    if "mrope_delta" in inputs:
        _update_tensor(digest, torch.as_tensor(inputs["mrope_delta"]))
    return digest.digest()


def prefix_namespace(seq, base):
    identity = getattr(seq, "image_digest", None)
    if identity is None:
        return base
    return struct.unpack("<4Q", hashlib.sha256(struct.pack("<4Q", *base) + identity).digest())


def planning_tokens(seq, tokens):
    """Tag the radix root only in Python planning keys, never model token IDs."""
    identity = getattr(seq, "image_digest", None)
    if identity is None:
        return tokens
    tagged = tokens.copy()
    tagged[0] = -1 - ((int.from_bytes(identity, "big") << 64) | tokens[0])
    return tagged
