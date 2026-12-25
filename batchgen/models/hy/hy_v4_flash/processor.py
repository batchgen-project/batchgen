"""Image and video preprocessing and prompt positions for HY4 Flash, independent of serving."""

import base64
import hashlib
import io
import json
import math
import struct
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from .vision import HyV4FlashVisionConfig, media_grids

_DEFAULT_CONFIG = HyV4FlashVisionConfig()

IMAGE_START, IMAGE_END, IMAGE_TOKEN, IMAGE_NEWLINE = (
    120118,
    120119,
    120120,
    120121,
)
VIDEO_START, VIDEO_END, VIDEO_TOKEN = 120122, 120123, 120124
_DELIMITERS = {
    IMAGE_TOKEN: (IMAGE_START, IMAGE_END),
    VIDEO_TOKEN: (VIDEO_START, VIDEO_END),
}
THETA = {
    "sliding_attention": 1e4,
    "deepseek_sparse_attention": 1e7,
    "compressed_indexer": 1e7,
}


def _image(part):
    kind = part["type"]
    data = part["image_url"]["url"] if kind == "image_url" else part["image"]
    if isinstance(data, Image.Image):
        return data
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
            return image.convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid inline image") from exc


@dataclass
class _Video:
    frames: list
    metadata: dict


_VIDEO_FIELDS = ("frame_indices", "timestamps_sec", "sample_fps", "source_fps")


def _sample_frames(part):
    """Mirror sequence.video for already sampled PIL frames on image-only builds."""
    source = part.get("video")
    if part["type"] == "video_url" or isinstance(source, (bytes, str)):
        raise RuntimeError(
            "Container decoding requires batchgen.sequence.video"
        )
    if (
        not isinstance(source, (list, tuple))
        or not source
        or not all(isinstance(frame, Image.Image) for frame in source)
    ):
        raise ValueError("Expected a non-empty sequence of PIL frames")
    fps = part.get("fps", 1.0)
    lo, hi = part.get("min_frames", 1), part.get("max_frames", 32)
    if fps is not None:
        if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be finite and positive")
        fps = float(fps)
    if type(lo) is not int or type(hi) is not int or not 1 <= lo <= hi:
        raise ValueError("Expected integer 1 <= min_frames <= max_frames")
    total = len(source)
    count = max(lo, min(total, hi))
    indices = tuple(i * (total - 1) // max(1, count - 1) for i in range(count))
    digest = hashlib.sha256(b"video-v1")
    digest.update(json.dumps([fps, lo, hi]).encode())
    digest.update(b"frames")
    frames = []
    for i, frame in enumerate(source):
        rgb = frame.convert("RGB")
        digest.update(json.dumps(rgb.size).encode())
        digest.update(rgb.tobytes())
        while len(frames) < count and indices[len(frames)] == i:
            frames.append(rgb)
    rate = fps or 1.0
    return _Video(
        frames,
        dict(
            source_digest=digest.hexdigest(),
            frame_indices=indices,
            timestamps_sec=tuple(i / rate for i in indices),
            source_fps=rate,
            sample_fps=rate * (count / total),
        ),
    )


def _video(part):
    video = part.get("video_metadata")
    frames = part.get("video")
    if video is None or not isinstance(frames, (list, tuple)):
        try:
            from batchgen.sequence.video import decode_video, parse_video_source
        except ModuleNotFoundError as exc:
            if exc.name != "batchgen.sequence.video":
                raise
            return _sample_frames(part)
        video = decode_video(*parse_video_source(part))
        frames = video.frames
    if (
        not frames
        or len(frames) != len(video.frame_indices)
        or len(frames) != len(video.timestamps_sec)
    ):
        raise ValueError("Video frames and sampling metadata disagree")
    return _Video(
        frames,
        {k: getattr(video, k) for k in ("source_digest", *_VIDEO_FIELDS)},
    )


def message_media(messages):
    """Collect PIL images and decoded videos in template order."""
    media = []
    for message in messages:
        parts = message.get("content")
        if not isinstance(parts, list):
            continue
        for part in parts:
            kind = part["type"]
            if kind == "text":
                continue
            if message["role"] == "system":
                raise ValueError(
                    "A system message cannot contain images or videos"
                )
            if kind in ("image", "image_url"):
                media.append(_image(part))
            elif kind in ("video", "video_url"):
                media.append(_video(part))
            else:
                raise ValueError("Unsupported multimodal content")
    return media


def message_images(messages):
    for item in message_media(messages):
        if isinstance(item, _Video):
            raise ValueError("Expected only images")
        yield item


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


def compute_mrope_positions(input_ids, grid_thw=(), config=None):
    """Return CPU [T,H,W] positions and the offset to add to physical decode positions."""
    if config is None:
        config = _DEFAULT_CONFIG
    ids = _ids(input_ids)
    grids = media_grids(grid_thw, config)
    pos = torch.empty((3, len(ids)), dtype=torch.long)
    cursor = base = item = 0
    while cursor < len(ids):
        token = ids[cursor]
        if token not in _DELIMITERS:
            start = cursor
            while cursor < len(ids) and ids[cursor] not in _DELIMITERS:
                marker = ids[cursor]
                if marker == IMAGE_NEWLINE:
                    raise ValueError("Unexpected image newline")
                for pad, (opening, closing) in _DELIMITERS.items():
                    if (
                        marker == opening
                        and ids[cursor + 1 : cursor + 2] != [pad]
                    ) or (
                        marker == closing
                        and (not cursor or ids[cursor - 1] != pad)
                    ):
                        raise ValueError("Malformed media delimiter")
                cursor += 1
            pos[:, start:cursor] = torch.arange(base, base + cursor - start)
            base += cursor - start
            continue
        opening, closing = _DELIMITERS[token]
        if item >= len(grids) or not cursor or ids[cursor - 1] != opening:
            raise ValueError("Unexpected visual token")
        t, h, w = grids[item]
        if token == IMAGE_TOKEN and t != 1:
            raise ValueError("Expected a single frame for an image")
        rows, cols = (
            h // config.spatial_merge_size,
            w // config.spatial_merge_size + 1,
        )
        per_frame = rows * cols
        end = cursor + t * per_frame
        if (
            end >= len(ids)
            or ids[end] != closing
            or ids[cursor:end] != [token] * (end - cursor)
        ):
            raise ValueError(
                "Media token count or delimiter disagrees with grid"
            )
        offsets = torch.arange(end - cursor)
        pos[0, cursor:end] = base + offsets // per_frame
        pos[1, cursor:end] = base + offsets % per_frame // cols
        pos[2, cursor:end] = base + offsets % cols
        base += max(t, rows, cols)
        cursor = end
        item += 1
    if item != len(grids):
        raise ValueError("Unused media grid")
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


def _resize(h, w, c, minimum, maximum):
    if min(h, w) <= 0:
        raise ValueError("Invalid image dimensions")
    unit = c.patch_size * c.spatial_merge_size
    lo, hi = minimum // unit, maximum // unit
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


def smart_resize_video(h, w, config):
    return _resize(
        h, w, config, config.video_min_image_size, config.video_max_image_size
    )


class HYV4FlashProcessor:
    """Consumes tokenized template output and media in placeholder order."""

    def __init__(self, config=None, processor_config=None):
        if config is None:
            config = _DEFAULT_CONFIG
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
        return _resize(h, w, c, c.min_image_size, c.max_image_size)

    def smart_resize_video(self, h, w):
        return smart_resize_video(h, w, self.config)

    def preprocess(self, image):
        rgb = image.convert("RGB")
        digest = hashlib.sha256(
            struct.pack(">II", *rgb.size) + rgb.tobytes()
        ).hexdigest()
        h, w = self.smart_resize(rgb.height, rgb.width)
        pixels, grid = self._patches(rgb, h, w)
        return pixels, (1, *grid), digest

    def _patches(self, rgb, h, w):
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
        return patches.bfloat16(), (gh, gw)

    def serving_inputs(self, input_ids, media=(), *, images=None):
        """Convert the binary visual mask to per-request media indices."""
        inputs = self(input_ids, media, images=images)
        ids = inputs["input_ids"]
        starts = (ids == IMAGE_START) | (ids == VIDEO_START)
        inputs["token_types"] = (
            starts.cumsum(0)
            .sub_(1)
            .masked_fill_(inputs["token_types"] == 0, -1)
        )
        return inputs

    def __call__(self, input_ids, media=(), *, images=None):
        if images is not None:
            if media:
                raise ValueError("Supply media or images, not both")
            media = images
        ids = _ids(input_ids)
        if ids.count(IMAGE_TOKEN) + ids.count(VIDEO_TOKEN) != len(media):
            raise ValueError("Media count disagrees with placeholders")
        expanded, patches, grids, digests = [], [], [], []
        kinds, videos = [], []
        merge = self.config.spatial_merge_size
        for i, token in enumerate(ids):
            if token not in _DELIMITERS:
                expanded.append(token)
                continue
            opening, closing = _DELIMITERS[token]
            if not i or ids[i - 1 : i + 2] != [opening, token, closing]:
                raise ValueError("Expected template media placeholder")
            item = media[len(grids)]
            video = isinstance(item, _Video)
            if video != (token == VIDEO_TOKEN):
                raise ValueError("Media type disagrees with placeholder")
            if video:
                videos.append(item.metadata)
                first = item.frames[0]
                size = self.smart_resize_video(first.height, first.width)
                for frame in item.frames:
                    pixels, hw = self._patches(frame.convert("RGB"), *size)
                    patches.append(pixels)
                grid = (len(item.frames), *hw)
            else:
                pixels, grid, digest = self.preprocess(item)
                patches.append(pixels)
                digests.append(digest)
            grids.append(grid)
            kinds.append(int(video))
            t, h, w = grid
            expanded.extend([token] * (t * (h // merge) * (w // merge + 1)))
        positions, delta = compute_mrope_positions(expanded, grids, self.config)
        tokens = torch.tensor(expanded, dtype=torch.long)
        mask = (tokens == IMAGE_TOKEN) | (tokens == VIDEO_TOKEN)
        inputs = dict(
            input_ids=tokens,
            token_types=mask.long(),
            media_types=torch.tensor(kinds, dtype=torch.long),
            image_token_indices=mask.nonzero().flatten(),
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
            mrope_delta=delta,
        )
        if videos:
            sources = [v["source_digest"] for v in videos]
            inputs.update(
                video_meta=videos, video_digests=sources, source_digests=sources
            )
            for field in _VIDEO_FIELDS:
                inputs[field] = [v[field] for v in videos]
        return inputs
