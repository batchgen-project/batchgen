"""Inline video ingestion on the host. No client-supplied filenames or URLs."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from PIL import Image


def _validate_rate(rate):
    if type(rate) not in (float, int) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("fps must be finite and positive")


@dataclass(frozen=True)
class VideoSampleConfig:
    fps: float | None = 1.0
    max_frames: int = 32
    min_frames: int = 1

    def __post_init__(self):
        if self.fps is not None:
            _validate_rate(self.fps)
        if (
            type(self.min_frames) is not int
            or type(self.max_frames) is not int
            or not 1 <= self.min_frames <= self.max_frames
        ):
            raise ValueError("expected integer 1 <= min_frames <= max_frames")


@dataclass
class DecodedVideo:
    frames: list[Image.Image]
    source_fps: float
    sample_fps: float
    total_frames: int
    frame_indices: tuple[int, ...]
    timestamps_sec: tuple[float, ...]
    source_digest: str
    backend: str


def _source(value):
    if isinstance(value, str):
        header, _, data = value.partition(",")
        if not re.fullmatch(r"data:video/[\w.+-]+;base64", header, re.ASCII):
            raise ValueError(
                "expected inline data:video URL, paths and remote URLs are forbidden"
            )
        value = base64.b64decode(data, validate=True)
    if isinstance(value, bytes):
        if value:
            return value
    elif (
        isinstance(value, Sequence)
        and value
        and all(isinstance(f, Image.Image) for f in value)
    ):
        return value
    raise ValueError("video requires non-empty bytes or PIL frames")


def parse_video_source(part: dict):
    """Return validated inline data and options. Nested options take precedence."""
    if not isinstance(part, dict):
        raise ValueError("expected video content part")
    options = part
    if part.get("type") == "video_url":
        nested = part.get("video_url")
        if not isinstance(nested, dict) or not isinstance(
            nested.get("url"), str
        ):
            raise ValueError("video_url requires an inline url")
        value = nested["url"]
        options = {**part, **nested}
    elif part.get("type") == "video":
        value = part.get("video")
    else:
        raise ValueError("expected video or video_url")
    keys = ("fps", "min_frames", "max_frames")
    return _source(value), VideoSampleConfig(
        **{k: options[k] for k in keys if k in options}
    )


def select_frame_indices(
    total_frames: int, source_fps: float, config: VideoSampleConfig
) -> tuple[tuple[int, ...], float]:
    """Space samples across both endpoints, repeating only to meet min_frames."""
    if type(total_frames) is not int or total_frames < 1:
        raise ValueError("total_frames must be a positive integer")
    _validate_rate(source_fps)
    count = total_frames
    if config.fps is not None and config.fps < source_fps:
        count = round(total_frames * (config.fps / source_fps))
    count = max(config.min_frames, min(count, config.max_frames))
    indices = tuple(
        i * (total_frames - 1) // max(1, count - 1) for i in range(count)
    )
    return indices, source_fps * (count / total_frames)


def _decord(path, config):
    import decord

    reader = decord.VideoReader(str(path), fault_tol=0)
    fps = float(reader.get_avg_fps())
    indices, _ = select_frame_indices(len(reader), fps, config)
    frames = [
        Image.fromarray(frame) for frame in reader.get_batch(indices).asnumpy()
    ]
    return frames, len(reader), fps


def _sample_stream(stream, total, fps, config, to_rgb):
    indices, _ = select_frame_indices(total, fps, config)
    wanted = set(indices)
    frames = {}
    count = 0
    for i, frame in enumerate(stream):
        if i in wanted:
            frames[i] = to_rgb(frame)
        count += 1
    if count != total:
        raise RuntimeError(f"decoded {count} of {total} video frames")
    return [frames[i] for i in indices], total, fps


def _av(path, config):
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return _sample_stream(
            container.decode(video=0),
            stream.frames,
            float(stream.average_rate),
            config,
            lambda frame: frame.to_image(),
        )


def _cv2(path, config):
    import cv2

    reader = cv2.VideoCapture(str(path))

    def frames():
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            yield frame

    try:
        return _sample_stream(
            frames(),
            int(reader.get(cv2.CAP_PROP_FRAME_COUNT)),
            reader.get(cv2.CAP_PROP_FPS),
            config,
            lambda frame: Image.fromarray(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ),
        )
    finally:
        reader.release()


def _imageio(path, config):
    import imageio.v2 as imageio

    with imageio.get_reader(str(path), "ffmpeg") as reader:
        return _sample_stream(
            reader,
            reader.count_frames(),
            reader.get_meta_data()["fps"],
            config,
            Image.fromarray,
        )


def _run(args):
    result = subprocess.run(args, capture_output=True, stdin=subprocess.DEVNULL)
    if result.returncode or result.stderr:
        raise RuntimeError(
            result.stderr.decode(errors="replace") or "video subprocess failed"
        )
    return result.stdout


def _ffmpeg(path, config):
    probe, decoder = shutil.which("ffprobe"), shutil.which("ffmpeg")
    if not probe or not decoder:
        raise RuntimeError("ffprobe and ffmpeg are required")
    source = [
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "mov,matroska,avi,flv,mpeg,mpegts,ogg,asf,webm",
        "-i",
        str(path),
    ]
    probe_args = [probe, "-v", "error", "-select_streams", "v:0", "-of", "json"]
    metadata = json.loads(
        _run([*probe_args, "-show_streams", "-show_format", *source])
    )
    if not metadata.get("streams"):
        raise ValueError("no video stream")
    stream = metadata["streams"][0]
    width, height = stream["width"], stream["height"]
    for key in ("avg_frame_rate", "r_frame_rate"):
        try:
            fps = float(Fraction(stream[key]))
            _validate_rate(fps)
            break
        except (KeyError, ValueError, ZeroDivisionError):
            continue
    else:
        raise ValueError("invalid video frame rate")
    total = stream.get("nb_frames")
    if total in (None, "N/A", "0"):
        # Duration can include audio or partial frames. Prefer an exact count.
        counted = json.loads(
            _run(
                [
                    *probe_args,
                    "-count_frames",
                    "-show_entries",
                    "stream=nb_read_frames",
                    *source,
                ]
            )
        )
        total = counted["streams"][0].get("nb_read_frames")
        if total in (None, "N/A"):
            duration = stream.get("duration")
            if duration in (None, "N/A"):
                duration = metadata["format"]["duration"]
            total = round(float(duration) * fps)
    total = int(total)
    indices, _ = select_frame_indices(total, fps, config)
    unique = sorted(set(indices))
    select = "+".join(f"eq(n\\,{i})" for i in unique)
    raw = _run(
        [
            decoder,
            "-v",
            "error",
            "-xerror",
            "-noautorotate",
            *source,
            "-map",
            "0:v:0",
            "-vf",
            f"select={select}",
            "-vsync",
            "0",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
    )
    size = width * height * 3
    if size <= 0 or len(raw) != size * len(unique):
        raise RuntimeError("incomplete video frame extraction")
    frames = {
        i: Image.frombytes(
            "RGB", (width, height), raw[j * size : (j + 1) * size]
        )
        for j, i in enumerate(unique)
    }
    return [frames[i] for i in indices], total, fps


_BACKENDS = {
    "decord": _decord,
    "av": _av,
    "cv2": _cv2,
    "imageio": _imageio,
    "ffmpeg": _ffmpeg,
}


def decode_video(
    source, config: VideoSampleConfig = VideoSampleConfig()
) -> DecodedVideo:
    """Pre-extracted frames are already sampled at the requested rate (default 1 Hz)."""
    source = _source(source)
    digest = hashlib.sha256(b"video-v1")
    digest.update(
        json.dumps(
            [
                float(config.fps) if config.fps else None,
                config.min_frames,
                config.max_frames,
            ]
        ).encode()
    )
    if isinstance(source, bytes):
        digest.update(b"container")
        digest.update(source)
        errors = []
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "video.mp4"
            path.write_bytes(source)
            for backend, decode in _BACKENDS.items():
                try:
                    # Optional libraries auto-detect playlist demuxers and cannot
                    # all restrict protocols. Only give them binary containers.
                    if backend != "ffmpeg" and not (
                        source[4:8] in (b"ftyp", b"moov", b"mdat")
                        or source.startswith(
                            (b"\x1aE\xdf\xa3", b"RIFF", b"FLV", b"OggS")
                        )
                    ):
                        continue
                    frames, total, fps = decode(path, config)
                    indices, rate = select_frame_indices(total, fps, config)
                    if len(frames) != len(indices):
                        raise RuntimeError("incomplete video decode")
                    break
                except Exception as exc:
                    errors.append(f"{backend}: {exc}")
            else:
                raise RuntimeError("video decode failed: " + "; ".join(errors))
    else:
        backend = "frames"
        total, fps = len(source), float(config.fps or 1)
        indices, rate = select_frame_indices(total, fps, config)
        digest.update(b"frames")
        frames = []
        for i, frame in enumerate(source):
            rgb = frame.convert("RGB")
            digest.update(json.dumps(rgb.size).encode())
            digest.update(rgb.tobytes())
            while len(frames) < len(indices) and indices[len(frames)] == i:
                frames.append(rgb)
    return DecodedVideo(
        frames,
        fps,
        rate,
        total,
        indices,
        tuple(i / fps for i in indices),
        digest.hexdigest(),
        backend,
    )
