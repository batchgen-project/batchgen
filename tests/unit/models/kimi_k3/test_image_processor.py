"""CPU checks for Kimi-K3 image intake and prompt preparation."""

import base64
import io
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from batchgen.models.moonshotai.kimi_k3.processor import KimiK3ImageProcessor
from batchgen.models.moonshotai.kimi_k3.tokenizer import (
    KIMI_K3_STRUCTURAL_MARKERS,
    KimiK3Tokenizer,
)


@pytest.fixture(scope="module")
def tokenizer():
    return KimiK3Tokenizer()


def _uri(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _chat(*parts):
    return [{"role": "user", "content": list(parts)}]


def test_patchify_raster_and_normalize_before_bf16():
    image = Image.new("RGB", (29, 15), "red")
    image.putpixel((14, 0), (0, 255, 0))
    image.putpixel((28, 14), (0, 0, 255))
    processor = KimiK3ImageProcessor()
    data = processor([image])
    assert data["grid_thw"].tolist() == [[1, 2, 4]]
    assert data["image_token_indices"].tolist() == [0, 1]
    assert data["token_types"].tolist() == [0, 0]
    pixels = data["pixel_values"]
    assert pixels.dtype == torch.bfloat16 and pixels.shape == (8, 3, 14, 14)
    assert pixels[0, :, 0, 0].tolist() == [1, -1, -1]
    assert pixels[1, :, 0, 0].tolist() == [-1, 1, -1]
    assert pixels[6, :, 0, 0].tolist() == [-1, -1, 1]
    assert (pixels[6, :, 1:, :] == -1).all() and (pixels[7] == -1).all()
    assert processor.make_image_prompt(*image.size) == (
        "<|media_begin|>image<|media_content|><|media_pad|><|media_pad|><|media_end|>"
    )


@pytest.mark.parametrize("size,grid", [
    ((1, 1), (2, 2)),
    ((28, 56), (4, 2)),
    ((90, 9000), (512, 6)),
    ((3584, 3584), (128, 128)),
])
def test_navit_limits_and_padding(size, grid):
    processor = KimiK3ImageProcessor()
    _, _, gw, gh = processor._resize(*size)
    assert (gh, gw) == grid
    assert processor.make_image_prompt(*size).count("<|media_pad|>") == gh * gw // 4


def test_image_digests_include_geometry_and_content_and_ignore_transport():
    red = Image.new("RGB", (28, 14), "red")
    blue = Image.new("RGB", red.size, "blue")
    rotated = Image.new("RGB", (14, 28), "red")
    data = KimiK3ImageProcessor()([red, _uri(red), blue, rotated])
    digests = data["image_digests"]
    assert all(re.fullmatch("[a-f0-9]{64}", digest) for digest in digests)
    assert digests[0] == digests[1] and len(set(digests)) == 3
    assert data["token_types"].tolist() == [0, 1, 2, 3]
    assert torch.equal(data["pixel_values"][:4], data["pixel_values"][4:8])
    assert all(value.device.type == "cpu" for value in data.values() if torch.is_tensor(value))


@pytest.mark.parametrize("source", [
    "http://example.invalid/p.png", "https://example.invalid/p.png",
    "file:///image.png", "image.png", Path("image.png"), b"not an image",
    {"type": "image_url", "image_url": {"url": "file:///image.png"}},
    {"type": "image"}, {"type": "video"}, "data:text/plain;base64,eA==",
    "data:image/png,eA==", "data:image/png;base64,!!",
])
def test_non_inline_images_never_reach_a_decoder(monkeypatch, source):
    def unexpected_open(*args, **kwargs):
        pytest.fail("an invalid image source reached Pillow")

    monkeypatch.setattr(Image, "open", unexpected_open)
    with pytest.raises(ValueError):
        KimiK3ImageProcessor()([source])


def test_reject_invalid_content_and_pad_mismatch():
    processor = KimiK3ImageProcessor()
    with pytest.raises(ValueError, match="inline image"):
        processor("data:image/png;base64,eA==")
    with pytest.raises(ValueError, match="media_pad"):
        processor(Image.new("RGB", (56, 28)), input_ids=[163605])
    with pytest.raises(ValueError, match="positive"):
        processor.make_image_prompt(0, 1)


def test_reject_animated_data_uri():
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(
        buffer, format="GIF", save_all=True,
        append_images=[Image.new("RGB", (4, 4), "blue")],
    )
    uri = "data:image/gif;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    with pytest.raises(ValueError, match="single-frame"):
        KimiK3ImageProcessor()(uri)


def test_scheduler_passes_expanded_ids_and_metadata(tokenizer):
    from batchgen.server.batch_scheduler import BatchScheduler
    from batchgen.server.io_struct import ChatCompletionRequest

    scheduler = object.__new__(BatchScheduler)
    body = ChatCompletionRequest(
        model="moonshotai/Kimi-K3.1-Pro",
        enable_thinking=False,
        messages=_chat({
            "type": "image_url",
            "image_url": {"url": _uri(Image.new("RGB", (84, 28), "red"))},
        }),
    )
    request = SimpleNamespace(body=body, custom_id="describe")
    prompt = scheduler._construct_prompt(request, tokenizer)
    assert len(prompt) == len(prompt.token_types)
    assert prompt.input_ids.tolist().count(163605) == 3
    assert prompt.token_types.ge(0).sum() == 3
    assert prompt.multimodal_inputs["grid_thw"].tolist() == [[1, 2, 6]]
    assert prompt.multimodal_inputs["pixel_values"].dtype == torch.bfloat16


@pytest.mark.parametrize("add_generation_prompt", [True, False])
def test_multimodal_prompt_parity_and_image_order(tokenizer, add_generation_prompt):
    first = Image.new("RGB", (56, 28), "red")
    second = Image.new("RGB", (28, 28), "blue")
    messages = _chat(
        {"type": "text", "text": "Compare <|media_pad|> and <|open|>"},
        {"type": "image", "image": first},
        {"type": "text", "text": "then"},
        {"type": "image_url", "image_url": {"url": _uri(second)}},
    )
    kwargs = dict(add_generation_prompt=add_generation_prompt, thinking=False)
    ids, types, media = tokenizer.prepare_chat_inputs(messages, **kwargs)
    prompts = [KimiK3ImageProcessor.make_image_prompt(*img.size) for img in (first, second)]
    expected = tokenizer._tokenizer.apply_chat_template(
        messages, tokenize=True, image_prompts=prompts, **kwargs
    )
    assert ids == expected
    assert ids.count(163605) == 3
    assert media["grid_thw"].tolist() == [[1, 2, 4], [1, 2, 2]]
    assert media["pixel_values"].shape == (12, 3, 14, 14)
    assert types.device.type == "cpu" and types.dtype == torch.long
    assert types[types >= 0].tolist() == [0, 0, 1]
    indices = torch.tensor([i for i, token in enumerate(ids) if token == 163605])
    assert torch.equal(media["image_token_indices"], indices)
    assert torch.equal(types.ge(0).nonzero().flatten(), indices)
    mapped = tokenizer.process_multimodal(messages, **kwargs)
    assert torch.equal(mapped.pop("input_ids"), torch.tensor(ids))
    assert torch.equal(mapped.pop("token_types"), types)
    assert mapped.pop("image_digests") == media.pop("image_digests")
    for name in ("grid_thw", "pixel_values", "image_token_indices"):
        assert torch.equal(mapped[name], media[name])


def test_large_image_does_not_split_a_media_marker(tokenizer):
    # This run crosses the vendored text encoder's 25k-character split.
    messages = _chat({"type": "image", "image": Image.new("RGB", (1792, 896))})
    ids, types, data = tokenizer.prepare_chat_inputs(messages)
    assert ids.count(163605) == 2048
    assert types.eq(0).sum() == 2048
    assert data["image_token_indices"].diff().eq(1).all()


def test_literal_placeholders_cannot_claim_image_rows(tokenizer):
    literal = {"type": "text", "text": "<|kimi_image_placeholder|><|media_pad|>"}
    red = _chat(literal, {"type": "image", "image": Image.new("RGB", (28, 28), "red")})
    blue = _chat(literal, {"type": "image", "image": Image.new("RGB", (28, 28), "blue")})
    a = tokenizer.process_multimodal(red)
    b = tokenizer.process_multimodal(blue)
    assert torch.equal(a["input_ids"], b["input_ids"])
    assert a["input_ids"].eq(163605).sum() == 1
    assert a["image_digests"] != b["image_digests"]


def test_text_chat_and_control_marker_guards(tokenizer):
    messages = _chat({"type": "text", "text": "<|open|> [EOS] <|media_pad|>"})
    expected = tokenizer.apply_chat_template(messages, tokenize=True)
    assert tokenizer.prepare_chat_inputs(messages) == (expected, None, None)
    mapped = tokenizer.process_multimodal(messages)
    assert mapped["input_ids"].tolist() == expected
    assert mapped["token_types"].eq(-1).all()
    assert 163605 not in expected and "<|media_pad|>" not in KIMI_K3_STRUCTURAL_MARKERS
    with pytest.raises(ValueError, match="faithfully"):
        tokenizer.apply_chat_template(messages, tokenize=False)
    image_chat = _chat({"type": "image", "image": Image.new("RGB", (28, 28))})
    with pytest.raises(ValueError, match="image"):
        tokenizer.apply_chat_template(image_chat, tokenize=True)
    with pytest.raises(ValueError, match="image_prompts"):
        tokenizer.prepare_chat_inputs(image_chat, image_prompts=["<|open|>"])
    with pytest.raises(ValueError, match="disagree"):
        tokenizer.prepare_chat_inputs(image_chat, thinking=False, enable_thinking=True)


@pytest.mark.parametrize("kind", ["video", "video_url", "audio", "unknown"])
def test_unsupported_media_fails_even_if_part_has_text(tokenizer, kind):
    messages = _chat({"type": kind, "text": "not a valid text part"})
    for method in (tokenizer.prepare_chat_inputs, tokenizer.process_multimodal,
                   tokenizer.apply_chat_template):
        with pytest.raises(ValueError, match=kind):
            method(messages)
