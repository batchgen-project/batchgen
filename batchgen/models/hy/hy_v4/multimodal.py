"""HY4 image rows for padded/packed prefill and paged decode.

Only the rotary lookup follows image coordinates. KV addressing and causal
bounds continue to use the worker's physical token offsets.
"""

from itertools import accumulate

import torch


def image_rows(vision, embeds, ids, token_types, positions, lengths, payloads):
    """Scatter intersecting image rows and return their three-axis coordinates."""
    from .processor import IMAGE_TOKEN

    if vision is None or embeds.dtype != torch.bfloat16:
        raise ValueError("Image prefill requires BF16 vision and token embeddings")
    if token_types is None or token_types.numel() != ids.numel():
        raise ValueError("Expected aligned image token types")
    bounds = list(accumulate(lengths, initial=0))
    if len(lengths) != len(payloads) or bounds[-1] != ids.numel():
        raise ValueError("Expected one payload per packed sequence")
    ids = ids.reshape(-1)
    token_types = token_types.reshape(-1)
    expected = torch.full_like(token_types, -1)
    rope = positions.reshape(1, -1).expand(3, -1).clone()
    for lo, hi, payload in zip(bounds, bounds[1:], payloads):
        if payload is None:
            continue
        start = payload.get("token_start", 0)
        end = payload.get("token_end", payload["position_ids"].size(1))
        if start < 0 or not 0 <= end - start <= hi - lo:
            raise ValueError("Image payload span disagrees with packed rows")
        prompt = payload["position_ids"][:, start:end]
        split = lo + prompt.size(1)
        rope[:, lo:split].copy_(prompt, non_blocking=True)
        # On re-entry the suffix may include already generated text.
        rope[:, split:lo + end - start] += payload["mrope_position_delta"]

        indices = payload["image_token_indices"]
        grid = payload["grid_thw"]
        pixels = payload["pixel_values"]
        if pixels.dtype != torch.bfloat16 or grid.is_cuda or indices.is_cuda:
            raise ValueError("Expected BF16 patches and host image metadata")
        offset = patch = 0
        for image, (_, h, w) in enumerate(grid.tolist()):
            size = h // 2 * (w // 2 + 1)
            local = indices[offset:offset + size] - start
            keep = ((local >= 0) & (local < end - start)).nonzero().flatten()
            if keep.numel():
                values = vision(pixels[patch:patch + h*w].to(ids.device), grid[image:image + 1])
                if values.dtype != embeds.dtype or values.shape != (size, embeds.size(1)):
                    raise ValueError("Invalid projected image shape or precision")
                dest = (local[keep] + lo).to(ids.device)
                expected[dest] = image
                embeds.index_copy_(0, dest, values.index_select(0, keep.to(ids.device)))
            offset += size
            patch += h*w
        if offset != len(indices) or patch != len(pixels):
            raise ValueError("Image grid disagrees with patches or image tokens")
    torch._assert_async(((expected == token_types) & ((expected >= 0) == (ids == IMAGE_TOKEN))).all(),
                        "Image token IDs and indices disagree")
    return rope


def decode_positions(model, positions, seq_ids):
    """Use host admission metadata in the current local order, including compaction."""
    deltas = getattr(model, "mrope_deltas", None)
    if not deltas:
        return positions
    offsets = tuple(deltas.get(seq_id, 0) for seq_id in seq_ids)
    cached = getattr(model, "_rope_offsets", None)
    if cached is None or cached[0] != offsets or cached[1].device != positions.device:
        host = torch.tensor(offsets, dtype=torch.int32, pin_memory=positions.is_cuda)
        cached = model._rope_offsets = (offsets, host.to(positions.device, non_blocking=True))
    return positions + cached[1]
