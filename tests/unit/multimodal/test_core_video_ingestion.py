"""Sampling, source validation, decoder ordering and real container decoding."""

from types import SimpleNamespace as NS

import torch
import shutil
import subprocess

import pytest
from PIL import Image

from batchgen.prefix_reuse.commit import build_prefix_commit_request
from batchgen.prefix_reuse.wave_plan import plan_wave_prefix_sharing
from batchgen.sequence import (
    SequenceBatch,
    SequenceEntry,
    SequenceStatus,
    video,
)
from batchgen.sequence.multimodal import (
    media_identity,
    planning_tokens,
    prefix_namespace,
)
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.spec_tap_store import SpecHiddenTapStore
from batchgen.sequence.video import (
    VideoSampleConfig,
    decode_video,
    parse_video_source,
    select_frame_indices,
)


@pytest.mark.parametrize(
    "kwargs",
    [{"fps": value} for value in (0, -1, float("nan"), float("inf"), True, "1")]
    + [
        dict(min_frames=0),
        dict(max_frames=1.5),
        dict(min_frames=3, max_frames=2),
    ],
)
def test_config(kwargs):
    with pytest.raises(ValueError):
        VideoSampleConfig(**kwargs)


@pytest.mark.parametrize(
    "total,fps,config,want",
    [
        (2, 1, VideoSampleConfig(min_frames=4), (0, 0, 0, 1)),
        (1, 30, VideoSampleConfig(), (0,)),
        (4, 2, VideoSampleConfig(None), (0, 1, 2, 3)),
        (9, 3, VideoSampleConfig(), (0, 4, 8)),
        (9, 3, VideoSampleConfig(10, 2), (0, 8)),
    ],
)
def test_select(total, fps, config, want):
    assert select_frame_indices(total, fps, config) == (
        want,
        fps * (len(want) / total),
    )
    assert select_frame_indices(total, fps, config)[0] == want


@pytest.mark.parametrize("total,rate", [(0, 1), (1, 0), (1, float("nan"))])
def test_invalid_metadata(total, rate):
    with pytest.raises(ValueError):
        select_frame_indices(total, rate, VideoSampleConfig())


def test_parse():
    url = "data:video/mp4;base64,YWJj"
    assert parse_video_source(
        dict(
            type="video_url",
            video_url=dict(url=url, fps=2),
            max_frames=4,
            min_frames=2,
        )
    ) == (b"abc", VideoSampleConfig(2, 4, 2))
    assert parse_video_source(dict(type="video", video=b"abc")) == (
        b"abc",
        VideoSampleConfig(),
    )


@pytest.mark.parametrize(
    "value",
    [
        "http://example.org",
        "https://example.org",
        "/file",
        "data:video/mp4;base64,",
        "data:video/mp4;base64,####",
        [],
        [None],
        b"",
        None,
    ],
)
def test_bad_source(value):
    for part in (
        dict(type="video", video=value),
        dict(type="video_url", video_url=dict(url=value)),
    ):
        with pytest.raises(ValueError):
            parse_video_source(part)


def test_frames():
    frames = [Image.new("L", (3, 3), i) for i in range(3)]
    config = VideoSampleConfig(2, 2)
    result = decode_video(frames, config)
    assert result.frame_indices == (0, 2)
    assert result.timestamps_sec == (0, 1)
    assert [f.getpixel((0, 0)) for f in result.frames] == [(0, 0, 0), (2, 2, 2)]
    assert (
        result.source_digest
        == decode_video(tuple(frames), config).source_digest
    )
    assert result.source_digest != decode_video(frames).source_digest
    frames[1].putpixel((1, 1), 5)
    assert result.source_digest != decode_video(frames, config).source_digest


@pytest.mark.parametrize("chosen", ["decord", "av", "cv2", "imageio", "ffmpeg"])
def test_backend_order(monkeypatch, chosen):
    called = []

    def backend(name):
        def decode(path, config):
            called.append(name)
            if name != chosen:
                raise ImportError(name)
            return [Image.new("RGB", (2, 2))], 1, 1

        return decode

    names = ["decord", "av", "cv2", "imageio", "ffmpeg"]
    for name in names:
        monkeypatch.setitem(video._BACKENDS, name, backend(name))
    assert decode_video(b"0000ftypdummy").backend == chosen
    assert called == names[: names.index(chosen) + 1]


def test_unavailable(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="ffprobe"):
        decode_video(b"bad")


def test_corrupt():
    with pytest.raises(RuntimeError, match="video decode failed"):
        decode_video(b"corrupt")


@pytest.mark.skipif(
    not (shutil.which("ffprobe") and shutil.which("ffmpeg")),
    reason="requires ffmpeg and ffprobe",
)
def test_real_container(tmp_path, monkeypatch):
    path = tmp_path / "test.mp4"
    colors = [
        bytes(color) * 256 for color in ((255, 0, 0), (0, 255, 0), (0, 0, 255))
    ]
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "16x16",
            "-r",
            "3",
            "-i",
            "pipe:0",
            "-c:v",
            "mpeg4",
            str(path),
        ],
        input=b"".join(colors),
        check=True,
    )
    monkeypatch.setattr(video, "_BACKENDS", {"ffmpeg": video._ffmpeg})
    result = decode_video(path.read_bytes(), VideoSampleConfig(None))
    assert result.backend == "ffmpeg"
    assert result.source_fps == result.total_frames == 3
    assert result.frame_indices == (0, 1, 2)
    for i, frame in enumerate(result.frames):
        assert frame.mode == "RGB"
        assert frame.getpixel((0, 0))[i] > 220
    padded = decode_video(path.read_bytes(), VideoSampleConfig(min_frames=5))
    assert padded.frame_indices == (0, 0, 1, 1, 2)


def sequence(value, index, **options):
    clip = decode_video(
        [Image.new("RGB", (2, 2), value)], VideoSampleConfig(**options)
    )
    data = dict(
        video_digests=[clip.source_digest],
        media_types=[1],
        frame_indices=clip.frame_indices,
        timestamps_sec=clip.timestamps_sec,
        sample_fps=clip.sample_fps,
    )
    return SequenceEntry(
        str(index),
        index,
        1026,
        4,
        multimodal_inputs=data,
        token_types=torch.tensor([-1] + [0] * 1024 + [-1]),
    )


@pytest.mark.parametrize(
    "value, options", [(2, {}), (1, {"fps": 2}), (1, {"max_frames": 2})]
)
def test_cache_namespace_and_wave_sharing(value, options):
    first, same, other = (
        sequence(1, 0),
        sequence(1, 1),
        sequence(value, 2, **options),
    )
    assert first.media_digest == same.image_digest != other.media_digest
    base = (1, 2, 3, 4)
    tokens = [7] + [120120] * 1024 + [9]
    commit = build_prefix_commit_request(
        namespace_digest=prefix_namespace(first, base),
        token_ids=tokens,
        publish_boundary_tokens=64,
        pages_by_group={0: range(16)},
    )

    def lookup(namespace, ids):
        hit = (
            tuple(namespace) == commit.namespace_digest
            and ids[:1024] == commit.token_ids[:1024]
        )
        span = NS(group_id=0, raw_end_token=1024, pages=range(16))
        return NS(
            common_cached_tokens=1024 if hit else 0,
            attachment_handle=int(hit),
            materialization_spans=[span] if hit else [],
        )

    state = PrefixReuseState()
    batch = SequenceBatch()
    batch.add_sequence(same)
    batch.add_sequence(other)
    state.attach_for_prefill(
        [same.uuid, other.uuid],
        global_batch=batch,
        coordinator=NS(lookup_and_attach=lookup),
        runtime=NS(namespace_digest=base, group_specs=[NS(raw_page_tokens=64)]),
        owns_local_sequence=lambda seq: True,
        owns_host_kv=lambda seq: True,
        trajectory_tokens=lambda seq, length: torch.tensor(tokens[:length]),
    )
    assert state.pop_state(same.global_idx).attached_tokens == 1024
    assert state.pop_state(other.global_idx).attached_tokens == 0
    for peer, share in [(same, True), (other, False)]:
        plan = plan_wave_prefix_sharing(
            [planning_tokens(seq, tokens) for seq in (first, peer)],
            block_tokens=64,
            pool_pages=64,
            chunk_tokens=4096,
        )
        assert (plan.saved_tokens > 0) == share
        pool = {seq.uuid: seq for seq in (first, peer)}
        segments = state.admission_shared_prefix_segments(
            list(pool),
            sequence_for=pool.get,
            tokens_for=lambda seq: tokens,
            credit_enabled=True,
        )
        assert bool(segments) == share
    assert tokens[0] == 7


def test_speculative_features_are_image_scoped():
    store = SpecHiddenTapStore([0])
    store.capture("a", {0: torch.ones(2, 3)}, torch.tensor([7, 120120]), 120120)
    store.entries["a"].image_digest = bytes.fromhex(sequence(1, 0).image_digest)
    store.on_sequences_finished(["a"])
    ids = [7, 120120]
    assert store.seed_prefix("text", ids) == 0
    assert (
        store.seed_prefix(
            "other", ids, image_digest=bytes.fromhex(sequence(2, 1).image_digest)
        )
        == 0
    )
    assert (
        store.seed_prefix("same", ids, image_digest=bytes.fromhex(sequence(1, 2).image_digest))
        == 2
    )


@pytest.mark.parametrize("shape", [(5, 3), (2, 3, 2, 2), (2, 2, 3, 2, 2)])
def test_media_layout_and_placement(shape):
    pixels = torch.ones(shape, dtype=torch.bfloat16)
    inputs = dict(
        grid_thw=torch.tensor([[1, 1, 1], [2, 1, 2]]),
        pixel_values=pixels,
        media_types=[0, 1],
    )
    types = torch.tensor([-1, 0, 1])
    digest = media_identity(inputs, types)
    assert len(digest) == 64
    assert digest != media_identity(inputs, types.flip(0))
    for field, value in dict(
        media_types=[1, 1],
        mrope_delta=1,
        video_fps=3,
        timestamps_sec=[0.5],
        image_digests=["image"],
        grid_thw=torch.tensor([[1, 1, 1], [1, 2, 2]]),
    ).items():
        assert digest != media_identity(dict(inputs, **{field: value}), types)
    pixels[-1] += 1
    assert digest != media_identity(inputs, types)
    with pytest.raises(ValueError, match="grid_thw"):
        media_identity(dict(inputs, pixel_values=pixels[:-1]))
    for field in ("pixel_values", "grid_thw", "mrope_delta"):
        with pytest.raises(ValueError, match="CPU"):
            media_identity(
                dict(inputs, **{field: torch.empty(1, device="meta")})
            )
    assert media_identity({}) is media_identity(None) is None


def test_eviction_replay_and_release():
    from batchgen.worker.prefill_engine import _prefill_media

    seq = sequence(1, 0)
    digest = seq.media_digest
    for status in (
        "IN_PREFILL",
        "PREFILLED",
        "IN_DECODE",
        "EVICTED",
        "IN_PREFILL",
    ):
        seq.status_transition(SequenceStatus[status])
    seq.prompt_length += 1
    assert seq.media_digest == digest
    kwargs = _prefill_media([seq], [3], starts=[1024])
    assert kwargs["token_types"].tolist() == [0, -1, -1]
    assert kwargs["multimodal_inputs"][0]["token_start"] == 1024
    seq.status_transition(SequenceStatus.PREFILLED)
    seq.status_transition(SequenceStatus.COMPLETED)
    assert seq.multimodal_inputs is seq.token_types is seq.media_digest is None
