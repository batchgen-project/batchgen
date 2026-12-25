"""CPU numerical tests and a full-size meta forward for the image tower."""

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from batchgen.models.hy.hy_v4 import vision
from batchgen.models.hy.hy_v4.processor import (
    HYV4Processor,
    compute_mrope_positions,
)
from batchgen.models.hy.hy_v4.vision import (
    HyV4VisionConfig,
    HyV4VisionEmbeddings,
    HyV4VisionEncoder,
)

HF = json.loads(
    Path(__file__).with_name("hf_config_tencent_hy4.json").read_text()
)
MARKER = [120118, 120120, 120119]
BF = torch.bfloat16


@pytest.fixture
def tiny():
    # Exercise the same operations without relaxing released config validation.
    return SimpleNamespace(
        **(
            vars(HyV4VisionConfig())
            | dict(
                hidden_size=16,
                num_attention_heads=2,
                intermediate_size=24,
                num_hidden_layers=40,
                out_hidden_size=12,
                patch_size=4,
                min_image_size=16,
                max_image_size=32,
            )
        )
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("num_hidden_layers", 26),
        ("unknown_field", 1),
        ("hidden_size", 0),
        ("num_attention_heads", 8),
        ("spatial_merge_size", 3),
        ("patch_size", -1),
        ("hidden_act", "relu"),
        ("perceive_pre_norm", False),
        ("num_key_value_heads", 4),
    ],
)
def test_config(key, value):
    config = HF["vision_config"].copy()
    assert HyV4VisionConfig.from_hf(config) == HyV4VisionConfig()
    with pytest.raises(ValueError, match=key):
        HyV4VisionConfig.from_hf(config | {key: value})
    del config["hidden_size"]
    with pytest.raises(ValueError, match="hidden_size"):
        HyV4VisionConfig.from_hf(config)


def test_release_manifest_and_forward():
    with torch.device("meta"):
        model = HyV4VisionEncoder(HyV4VisionConfig.from_hf(HF["vision_config"]))
        params = model.state_dict()
        assert len(model.layers) == 40 and len(params) == 649
        assert all(v.dtype == BF for v in params.values())
        assert params["embeddings.patch_embedding.weight"].shape == (
            1536,
            3,
            16,
            16,
        )
        assert params["embeddings.position_embedding.weight"].shape == (
            16385,
            1536,
        )
        assert params["layers.39.mlp.dense_h_to_4h.weight"].shape == (
            6144,
            1536,
        )
        assert params["perceive.proj.0.weight"].shape == (6144, 1536, 2, 2)
        assert params["perceive.proj.2.weight"].shape == (6144, 6144, 1, 1)
        y = model(torch.empty(1, 3, 512, 512, dtype=BF), [(1, 32, 32)])
        assert y.shape == (272, 6144) and y.dtype == BF


@pytest.mark.parametrize("h,w", [(4, 4), (2, 6), (6, 2), (8, 8)])
def test_position_sampling(tiny, h, w):
    emb = HyV4VisionEmbeddings(tiny)
    with torch.no_grad():
        emb.position_embedding.weight[0].fill_(float("nan"))
        emb.position_embedding.weight[1:].copy_(torch.arange(64)[:, None])

    def sample(n):
        return ((torch.arange(n) + 0.5) * 8 / (n + 0.1) - 0.5).clamp(0, 7)

    # Bilinear interpolation copies the source when both dimensions match.
    expected = (
        torch.arange(64)
        if (h, w) == (8, 8)
        else sample(h)[:, None] * 8 + sample(w)
    ).bfloat16()
    result = emb.interpolate_pos_encoding(h, w)
    torch.testing.assert_close(
        result, expected.reshape(1, -1, 1).expand_as(result), rtol=0, atol=0
    )


@torch.no_grad()
def test_loading_and_image_isolation(tiny):
    source = HyV4VisionEncoder(tiny)
    model = HyV4VisionEncoder(tiny)
    state = {"vit." + k: v for k, v in source.state_dict().items()}
    model.load_hf_weights(state)
    for key, value in model.state_dict().items():
        assert torch.equal(value, state["vit." + key])
    key = "vit.perceive.image_newline"
    for bad in (
        state | {"unknown": state[key]},
        state | {key: state[key].float()},
        state | {key: state[key][:1]},
        {k: v for k, v in state.items() if k != key},
    ):
        with pytest.raises(ValueError):
            model.load_hf_weights(bad)
    imgs = [
        Image.new("RGB", s, c)
        for s, c in [((24, 16), "red"), ((16, 32), "blue")]
    ]
    data = HYV4Processor(tiny)(MARKER + [5] + MARKER, imgs)
    pixels = data["pixel_values"]
    y = model(pixels, data["grid_thw"])
    assert y.shape == (20, 12) and y.dtype == BF and torch.isfinite(y).all()
    assert data["token_types"].sum() == len(y)
    assert torch.equal(y[[3, 7, 10, 13, 16, 19]], state[key].expand(6, -1))
    for x, expected, h, w in zip(
        pixels.split([24, 32]), y.split([8, 12]), [4, 8], [6, 4]
    ):
        chw = (
            x.view(h, w, 3, 4, 4)
            .permute(2, 0, 3, 1, 4)
            .reshape(1, 3, h * 4, w * 4)
        )
        torch.testing.assert_close(
            source(chw, image_grid_hw=[(h, w)]), expected
        )
    with pytest.raises(TypeError):
        model(pixels.float(), data["grid_thw"])
    for grids in ([(1, 4, 6)], [(2, 4, 6)], [(1, 3, 4)], [(1, 0, 4)]):
        with pytest.raises(ValueError):
            model(pixels, grids)


def test_vision_rotation(tiny):
    cos, sin = vision._rope_2d(tiny, 2, 2, "cpu")
    phase = torch.tensor(
        [[0.0, 0, 0, 0], [0, 0, 1, 0.01], [1, 0.01, 0, 0], [1, 0.01, 1, 0.01]]
    )
    torch.testing.assert_close(cos, phase.cos())
    torch.testing.assert_close(sin, phase.sin())
    x = torch.tensor([1.0, 0.0] * 4, dtype=BF).expand(4, -1)
    assert torch.equal(
        vision._rotate(x, (cos, sin)),
        torch.stack((cos, sin), -1).flatten(1).bfloat16(),
    )


@pytest.mark.parametrize(
    "size", [(1, 1), (3000, 3000), (100, 3000), (4096, 512), (740, 890)]
)
def test_resize(size):
    h, w = HYV4Processor().smart_resize(*size)
    assert all(512 <= v <= 2048 and v % 32 == 0 for v in (h, w))
    assert h // 32 * (w // 32 + 1) <= 4096


def test_processor():
    proc = HYV4Processor()
    red = Image.new("RGB", (512, 512), "red")
    blue = Image.new("RGB", (512, 512), "blue")
    a = proc([9] + MARKER + [8], [red])
    b = proc(MARKER + MARKER, [red, blue])
    assert a["input_ids"].tolist() == [9, 120118] + [120120] * 272 + [120119, 8]
    assert a["token_types"].tolist() == [0, 0] + [1] * 272 + [0, 0]
    assert b["grid_thw"].tolist() == [[1, 32, 32]] * 2
    assert b["pixel_values"].shape == (2048, 768)
    assert b["pixel_values"][0].view(3, -1)[:, 0].tolist() == [1, -1, -1]
    r, s = b["image_digests"]
    assert len(bytes.fromhex(r)) == 32 and r != s and a["image_digests"] == [r]
    with pytest.raises(ValueError):
        proc(MARKER, [])
    with pytest.raises(ValueError):
        proc([120120], [red])


@pytest.mark.parametrize("count", [1, 2])
def test_positions(count):
    ids = [7, 120118] + [120120] * 6 + [120119, 8]
    grid = [(1, 4, 4)]
    if count == 2:
        ids += [120118] + [120120] * 8 + [120119]
        grid.append((1, 8, 2))
    pos, delta = compute_mrope_positions(ids, grid)
    assert pos[:, :10].tolist() == [
        [0, 1, 2, 2, 2, 2, 2, 2, 5, 6],
        [0, 1, 2, 2, 2, 3, 3, 3, 5, 6],
        [0, 1, 2, 3, 4, 2, 3, 4, 5, 6],
    ]
    if count == 2:
        assert pos[:, 10:].tolist() == [
            [7] + [8] * 8 + [12],
            [7, 8, 8, 9, 9, 10, 10, 11, 11, 12],
            [7] + [8, 9] * 4 + [12],
        ]
    assert len(ids) + delta == pos.max() + 1
    more, _ = compute_mrope_positions(ids + [42], grid)
    assert (more[:, -1] == len(ids) + delta).all()
    with pytest.raises(ValueError):
        compute_mrope_positions(ids, [(1, 2, 2)] * count)


@pytest.fixture(scope="module")
def tokenizer():
    from batchgen.models.hy.hy_v4.tokenizer import HyV4Tokenizer

    return HyV4Tokenizer()


def _messages(*colors):
    content = [{"type": "text", "text": "Describe."}]
    for color in colors:
        buf = io.BytesIO()
        Image.new("RGB", (18, 12), color).save(buf, format="PNG")
        url = (
            "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        )
        content.append({"type": "image_url", "image_url": {"url": url}})
    return [{"role": "user", "content": content}]


def test_image_url_expansion_and_identity(tokenizer):
    red = tokenizer.process_multimodal(_messages("red"))
    blue = tokenizer.process_multimodal(_messages("blue"))
    both = tokenizer.process_multimodal(_messages("red", "blue"))
    assert torch.equal(red["input_ids"], blue["input_ids"])
    assert red["image_digests"] != blue["image_digests"]
    assert both["image_digests"] == red["image_digests"] + blue["image_digests"]
    assert both["grid_thw"].tolist() == [[1, 32, 48]] * 2
    assert torch.equal(
        both["pixel_values"],
        torch.cat([red["pixel_values"], blue["pixel_values"]]),
    )
    idx = both["image_token_indices"]
    assert both["token_types"][idx].tolist() == [0] * 400 + [1] * 400
    assert torch.equal(both["token_types"] == -1, both["input_ids"] != 120120)
    assert both["mrope_delta"] == both["mrope_position_delta"] == 2 * (25 - 400)
    assert both["position_ids"].shape == (3, len(both["input_ids"]))


@pytest.mark.parametrize("kind", ["video", "video_url"])
def test_video_rejected_before_render(tokenizer, kind):
    messages = [{"role": "user", "content": [{"type": kind}]}]
    with pytest.raises(ValueError, match="video"):
        tokenizer.process_multimodal(messages)
    with pytest.raises(ValueError, match="video"):
        tokenizer.apply_chat_template(messages)
    with pytest.raises(ValueError, match="video"):
        HYV4Processor()([120122, 120124, 120123])


def test_no_external_image_fetch(tokenizer):
    messages = _messages("red")
    messages[0]["content"][1]["image_url"]["url"] = (
        "https://example.org/test.png"
    )
    with pytest.raises(ValueError, match="inline"):
        tokenizer.process_multimodal(messages)
