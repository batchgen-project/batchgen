"""HY4 Flash video processing, packed prefill and frame isolation."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from batchgen.models.hy.hy_v4_flash.config import HyV4FlashConfig
from batchgen.models.hy.hy_v4_flash.processor import (
    HYV4FlashProcessor,
    compute_mrope_positions,
    message_media,
)
from batchgen.models.hy.hy_v4_flash.tokenizer import HyV4FlashTokenizer
from batchgen.models.hy.hy_v4_flash.vision import (
    HyV4FlashVisionConfig,
    HyV4FlashVisionEncoder,
)
from batchgen.models.hy.hy_v4_flash.wrappers import _scatter_visual

VIDEO = [120122, 120124, 120123]
BF = torch.bfloat16


@pytest.fixture(scope="module")
def tokenizer():
    return HyV4FlashTokenizer()


@pytest.fixture
def frames():
    return [Image.new("RGB", (1, 1), c) for c in ("red", "lime", "blue")]


def messages(*parts):
    return [dict(role="user", content=list(parts))]


@pytest.mark.parametrize(
    "key", ["video_start_token_id", "video_end_token_id", "video_token_id"]
)
def test_video_token_config(key):
    path = Path(__file__).with_name("hf_config_tencent_hy4_flash.json")
    config = json.loads(path.read_text())
    config[key] += 1
    with pytest.raises(ValueError):
        HyV4FlashConfig.from_hf(config).validate()


@pytest.mark.parametrize(
    "key",
    [
        "video_min_image_size",
        "video_max_image_size",
        "video_spatial_compression",
        "video_temporal_compression",
    ],
)
def test_video_geometry_config(key):
    path = Path(__file__).with_name("hf_config_tencent_hy4_flash.json")
    config = json.loads(path.read_text())["vision_config"]
    del config[key]
    with pytest.raises(ValueError):
        HyV4FlashVisionConfig.from_hf(config)
    config[key] = True if key.endswith("compression") else -1
    with pytest.raises(ValueError):
        HyV4FlashVisionConfig.from_hf(config)


def test_video_processor(frames):
    proc = HYV4FlashProcessor()
    assert proc.smart_resize_video(2048, 2048) == (768, 768)
    media = message_media(messages(dict(type="video", video=frames)))
    data = proc(VIDEO, media)
    assert data["input_ids"].tolist() == [120122] + [120124] * 216 + [120123]
    assert data["token_types"].tolist() == [0] + [1] * 216 + [0]
    assert data["grid_thw"].tolist() == [[3, 16, 16]]
    assert data["media_types"].tolist() == [1]
    pixels = data["pixel_values"]
    assert pixels.device.type == "cpu" and pixels.dtype == BF
    assert pixels.shape == (768, 768)
    assert pixels[::256, ::256].tolist() == [
        [1, -1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
    ]
    with pytest.raises(ValueError):
        proc([120118, 120120, 120119], media)


def test_mixed_media_scheduler(tokenizer, frames):
    prompt = messages(
        dict(type="image", image=frames[0]),
        dict(type="text", text="compare"),
        dict(type="video", video=frames),
        dict(type="image", image=frames[-1]),
    )
    data = tokenizer.process_multimodal(prompt)
    ids, types, payload = tokenizer.prepare_chat_inputs(prompt)
    assert ids == data["input_ids"].tolist()
    assert torch.equal(types, data["token_types"])
    assert "token_types" not in payload and "input_ids" not in payload
    assert payload["grid_thw"].tolist() == [
        [1, 32, 32],
        [3, 16, 16],
        [1, 32, 32],
    ]
    assert payload["media_types"].tolist() == [0, 1, 0]
    indices = payload["image_token_indices"]
    for x in (
        data["input_ids"],
        types,
        payload["media_types"],
        indices,
        payload["grid_thw"],
    ):
        assert x.device.type == "cpu" and x.dtype == torch.long
    assert indices.tolist() == [
        i for i, t in enumerate(ids) if t in (120120, 120124)
    ]
    assert types[indices].tolist() == [0] * 272 + [1] * 216 + [2] * 272
    assert types[types < 0].eq(-1).all() and (types >= 0).sum() == len(indices)
    assert payload["mrope_position_delta"] == payload["mrope_delta"]
    start = ids.index(120122)
    assert ids[start : start + 218] == [120122] + [120124] * 216 + [120123]


def test_predecoded_and_text(tokenizer, frames, monkeypatch):
    monkeypatch.setitem(sys.modules, "batchgen.sequence.video", None)
    metadata = SimpleNamespace(
        frames=frames,
        source_fps=8.0,
        sample_fps=2.0,
        total_frames=12,
        frame_indices=(0, 5, 11),
        timestamps_sec=(0.0, 0.625, 1.375),
        source_digest="a" * 64,
        backend="frames",
    )
    prompt = messages(dict(type="video", video=frames, video_metadata=metadata))
    ids, types, payload = tokenizer.prepare_chat_inputs(prompt)
    assert ids.count(120124) == (types == 0).sum() == 216
    assert payload["source_digests"] == [metadata.source_digest]
    for key in ("frame_indices", "timestamps_sec", "sample_fps", "source_fps"):
        assert payload[key] == [getattr(metadata, key)]
        assert payload["video_meta"][0][key] == getattr(metadata, key)
    text = [dict(role="user", content="Hello")]
    expected = tokenizer.apply_chat_template(
        text, tokenize=True, add_generation_prompt=False
    )
    assert tokenizer.prepare_chat_inputs(text, add_generation_prompt=False) == (
        expected,
        None,
        None,
    )


def test_sampling_identity(frames):
    def process(source, **options):
        media = message_media(
            messages(dict(type="video", video=source, **options))
        )
        return HYV4FlashProcessor().serving_inputs(VIDEO, media)

    base = process(frames, fps=2, max_frames=2)
    assert base["source_digests"] == [
        "f113b8f1192c5d0b4bdb55bec17231cd01a8018c4fb008b3d2b10fbcb8e219d3"
    ]
    assert base["frame_indices"] == [(0, 2)]
    assert base["timestamps_sec"] == [(0.0, 1.0)]
    assert base["sample_fps"] == pytest.approx([4 / 3])
    # The unsampled middle frame and the rate each affect source identity.
    for other in (
        process([frames[0], frames[0], frames[2]], fps=2, max_frames=2),
        process(frames, fps=1, max_frames=2),
    ):
        assert torch.equal(base["pixel_values"], other["pixel_values"])
        assert base["video_digests"] != other["video_digests"]
        assert base["video_meta"] != other["video_meta"]
    assert process(tuple(frames), min_frames=5)["frame_indices"] == [
        (0, 0, 1, 1, 2)
    ]


def test_inline_video_url(tokenizer, frames, monkeypatch):
    part = dict(
        type="video_url", video_url=dict(url="data:video/mp4;base64,AAAA")
    )
    options = object()

    def parse(source):
        assert source == part
        return b"container", options

    def decode(source, config):
        assert source == b"container" and config is options
        return SimpleNamespace(
            frames=frames,
            source_fps=1.0,
            sample_fps=1.0,
            frame_indices=(0, 1, 2),
            timestamps_sec=(0.0, 1.0, 2.0),
            source_digest="b" * 64,
        )

    module = SimpleNamespace(parse_video_source=parse, decode_video=decode)
    monkeypatch.setitem(sys.modules, "batchgen.sequence.video", module)
    ids, types, payload = tokenizer.prepare_chat_inputs(messages(part))
    assert ids.count(120124) == (types == 0).sum() == 216
    assert payload["video_digests"] == ["b" * 64]


def test_video_rejections(tokenizer, frames, monkeypatch):
    monkeypatch.setitem(sys.modules, "batchgen.sequence.video", None)
    system = [dict(role="system", content=[dict(type="video", video=frames)])]
    for method in (tokenizer.prepare_chat_inputs, tokenizer.process_multimodal):
        with pytest.raises(ValueError):
            method(system)
    for part in (
        dict(type="video", video=b"container"),
        dict(
            type="video_url", video_url=dict(url="data:video/mp4;base64,AAAA")
        ),
    ):
        with pytest.raises(RuntimeError):
            message_media(messages(part))


@pytest.mark.parametrize("t", [1, 3, 5])
def test_temporal_positions(t):
    ids = [7, 120122] + [120124] * (6 * t) + [120123, 8]
    grid = [(t, 4, 4)]
    pos, delta = compute_mrope_positions(ids, grid)
    for f in range(t):
        assert pos[:, 2 + 6 * f : 8 + 6 * f].tolist() == [
            [2 + f] * 6,
            [2, 2, 2, 3, 3, 3],
            [2, 3, 4, 2, 3, 4],
        ]
    end = 2 + max(t, 3)
    assert pos[:, -2:].tolist() == [[end, end + 1]] * 3
    more, _ = compute_mrope_positions(ids + [42], grid)
    assert len(ids) + delta == end + 2
    assert more[:, -1].tolist() == [len(ids) + delta] * 3


@pytest.mark.parametrize(
    "ids", [[120122], [120123], VIDEO, [120122, 120124, 120124, 120119]]
)
def test_invalid_video_spans(ids):
    with pytest.raises(ValueError):
        compute_mrope_positions(ids, [(1, 2, 2)] if 120124 in ids else [])


def test_partial_video_scatter():
    # Six tokens per frame. Skip frame zero, keep the last two tokens of
    # frame one and the first three of frame two, and skip frame three.
    pixels = torch.arange(64, dtype=BF)[:, None]
    payload = dict(
        grid_thw=torch.tensor([[4, 4, 4]]),
        pixel_values=pixels,
        image_token_indices=torch.arange(1, 25),
        token_start=11,
    )

    def vision(patches, grid):
        assert torch.equal(patches, pixels[16:48])
        assert grid.tolist() == [[2, 4, 4]]
        return torch.arange(6, 18, dtype=BF)[:, None]

    embeds = torch.zeros(6, 1, dtype=BF)
    ids = torch.tensor([7] + [120124] * 5)
    types = torch.tensor([-1] + [0] * 5)
    _scatter_visual(vision, embeds, ids, types, [0, 1, 6], [None, payload])
    assert embeds.flatten().tolist() == [0, 10, 11, 12, 13, 14]


def test_scatter_visual_aligns_token_types_device(monkeypatch):
    # Prefill engine supplies CPU token_types while input_ids reside on device;
    # _scatter_visual must move token_types to ids.device before comparing.
    moved: list[torch.device] = []
    orig_to = torch.Tensor.to

    def spy_to(self, *args, **kwargs):
        if self.dtype == torch.int64 and self.shape == (6,) and self.tolist() == [-1, 0, 0, 0, 0, 0]:
            moved.append(args[0] if args else kwargs.get("device"))
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", spy_to)
    pixels = torch.arange(64, dtype=BF)[:, None]
    payload = dict(
        grid_thw=torch.tensor([[4, 4, 4]]),
        pixel_values=pixels,
        image_token_indices=torch.arange(1, 25),
        token_start=11,
    )
    embeds = torch.zeros(6, 1, dtype=BF)
    ids = torch.tensor([7] + [120124] * 5)
    types = torch.tensor([-1] + [0] * 5, dtype=torch.int64)
    _scatter_visual(
        lambda patches, grid: torch.arange(6, 18, dtype=BF)[:, None],
        embeds,
        ids,
        types,
        [0, 1, 6],
        [None, payload],
    )
    assert ids.device in moved


@torch.no_grad()
def test_video_tower():
    config = HyV4FlashVisionConfig()
    tiny = SimpleNamespace(
        **(
            vars(config)
            | dict(
                hidden_size=16,
                num_attention_heads=2,
                intermediate_size=24,
                out_hidden_size=12,
                patch_size=4,
                min_image_size=16,
                max_image_size=32,
            )
        )
    )
    model = HyV4FlashVisionEncoder(tiny)
    assert len(model.layers) == 27
    pixels = torch.randn(32, 48, dtype=BF)
    y = model(pixels, [(2, 4, 4)])
    assert y.shape == (12, 12) and y.dtype == BF and torch.isfinite(y).all()
    for frame, expected in zip(pixels.chunk(2), y.chunk(2)):
        torch.testing.assert_close(model(frame, [(1, 4, 4)]), expected)
    with torch.device("meta"):
        full = HyV4FlashVisionEncoder(config)
        result = full(torch.empty(2, 3, 256, 256, dtype=BF), [(2, 16, 16)])
        assert result.shape == (144, 3072) and result.dtype == BF
