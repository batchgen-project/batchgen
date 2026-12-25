"""Host admission and raw vocabulary history for HY4 Flash image prompts."""
import base64
import hashlib
import io
import struct
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from batchgen.models.hy.hy_v4_flash.engram import Engram, hash_tokens
from batchgen.models.hy.hy_v4_flash.serving_engram import TokenHistory, packed_hash
from batchgen.models.hy.hy_v4_flash.tokenizer import HyV4FlashTokenizer


@pytest.fixture(scope="module")
def tokenizer():
    return HyV4FlashTokenizer()


def test_scheduler_inputs(tokenizer):
    images = [Image.new("RGB", size, color) for size, color in [
        ((64, 64), "red"), ((768, 512), "blue"),
    ]]
    buf = io.BytesIO()
    images[1].save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    messages = [dict(role="user", content=[
        dict(type="image", image=images[0]),
        dict(type="text", text="Compare"),
        dict(type="image_url", image_url=dict(url=url)),
    ])]
    data = tokenizer.process_multimodal(messages, add_generation_prompt=True)
    ids, types = data.pop("input_ids"), data.pop("token_types")
    grid, pixels = data["grid_thw"], data["pixel_values"]
    assert all(t.device.type == "cpu" and t.dtype == torch.long for t in (ids, types, grid))
    assert pixels.device.type == "cpu" and pixels.dtype == torch.bfloat16
    assert grid.shape == (2, 3)
    assert pixels.shape == (grid.prod(1).sum(), 768)
    assert ids.ndim == 1 and ids.shape == types.shape
    assert torch.equal(data["image_token_indices"], (ids == 120120).nonzero().flatten())
    assert (types[ids != 120120] == -1).all()
    assert data["mrope_delta"] == data["mrope_position_delta"] < 0
    assert data["position_ids"].shape == (3, len(ids))
    for index, (_, h, w) in enumerate(grid.tolist()):
        image = images[index]
        digest = hashlib.sha256(struct.pack(">II", *image.size) + image.tobytes()).hexdigest()
        assert data["image_digests"][index] == digest
        offsets = (types == index).nonzero().flatten()
        count = h // 2 * (w // 2 + 1)
        start = int(offsets[0])
        assert offsets.tolist() == list(range(start, start + count))
        assert ids[start - 1:start + count + 1].tolist() == [120118] + [120120] * count + [120119]


def test_external_image_is_rejected(tokenizer):
    with pytest.raises(ValueError, match="inline"):
        tokenizer.process_multimodal([dict(role="user", content=[
            dict(type="image_url", image_url=dict(url="file:///image.png")),
        ])])


def test_image_skip_preserves_two_raw_ids():
    spec = dict(seed=0, pad_id=120002, layer_head_vocab_sizes={"2": [[17], [23]]},
                n_head_per_ngram=1, max_ngram_size=3, n_embed_per_ngram=2)
    eng = Engram(SimpleNamespace(engram=spec, hidden_size=4, hc_mult=1, vocab_size=120832), 2)
    assert eng.skip_ids == (120002, 120120, 120124)
    table = torch.arange(eng.vocab_size, dtype=torch.int32)
    odd = torch.tensor([3, 5, 7])
    ids = torch.tensor([7, 120118, 120120, 120120, 120119, 9, 120124, 120002])
    args = table, odd, eng.primes, eng.pad_id, eng.skip_ids
    expected = hash_tokens(ids, ids[:0], *args)
    history = TokenHistory(1, eng.pad_id, "cpu")
    for i, token in enumerate(ids):
        old = history.device.flip(1)
        actual = packed_hash(token.view(1), old, torch.ones_like(old, dtype=torch.bool), *args)
        assert torch.equal(actual[0], expected[i])
        assert bool((actual == -1).all()) == (int(token) in eng.skip_ids)
        history.commit(0, token.view(1))
        if i == 4:
            assert history.host.tolist() == [[120120, 120119]]
    assert expected[5, 1] == ((9 * 3 ^ 120119 * 5 ^ 120120 * 7) % 23 + 17)
