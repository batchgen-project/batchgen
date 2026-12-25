"""Independent CPU oracles for patch order, hash history and the HC gate."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from batchgen.models.deepseek.deepseekv41_flash import (
    DeepSeekV41Aligner,
    DeepSeekV41EngramModule,
    DeepSeekV41EngramTokenizerMap,
    DeepSeekV41VisionTower,
    EngramLayout,
    HostEmbedding,
    NgramHashState,
    VisionConfig,
    merge_image_embeddings,
)
from batchgen_kernels.ue8m0 import BlockLinear


@pytest.mark.parametrize(
    "dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-3)]
)
def test_grid(dtype, tol):
    torch.manual_seed(12)
    c = VisionConfig(2, 16, 2, 24, 32, dim=8, dtype=dtype)
    tower, align = DeepSeekV41VisionTower(c), DeepSeekV41Aligner(c)
    patches = torch.randn(20, 3, 2, 2, dtype=dtype)
    grid = torch.tensor(
        [[i, i * 0.01, j, j * 0.01] for i in range(4) for j in range(5)]
    )[:, None]

    def rotate(x):
        a, b = x.float().chunk(2, -1)
        return torch.cat(
            [a * grid.cos() - b * grid.sin(), b * grid.cos() + a * grid.sin()],
            -1,
        ).to(dtype)

    def norm(x, w):
        h = x.float()
        return (
            h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6) * w.weight
        ).to(dtype)

    x = tower.patch_embed.proj(patches.flatten(1))
    for block in tower.blocks:
        q, k, v = (
            block.attn.wqkv(norm(x, block.norm1)).reshape(20, 3, 2, 8).unbind(1)
        )
        ctx = F.scaled_dot_product_attention(
            rotate(q).transpose(0, 1),
            rotate(k).transpose(0, 1),
            v.transpose(0, 1),
        )
        x = x + block.attn.wo(ctx.transpose(0, 1).reshape(20, 16))
        gate, up = block.mlp.w1(norm(x, block.norm2)).chunk(2, -1)
        x = x + block.mlp.w2(F.silu(gate) * up)
    x = norm(x, tower.norm)
    got = tower(patches, 4, 5)
    torch.testing.assert_close(got, x, atol=tol, rtol=0)
    padded = F.pad(x.view(4, 5, 16), (0, 0, 0, 1, 0, 2))
    windows = padded.view(2, 3, 2, 3, 16).permute(0, 2, 4, 1, 3).reshape(4, -1)
    rows = align.w2(F.gelu(align.w1(windows), approximate="none"))
    torch.testing.assert_close(align(got, 4, 5), rows, atol=tol, rtol=0)
    span = SimpleNamespace(
        start=1,
        types=torch.tensor([0, 1, 1, 2, 1, 1, 2, 3]),
        patches=patches,
        n_vit_h=4,
        n_vit_w=5,
    )
    h = torch.zeros(2, 10, 8, dtype=dtype)
    a, b, n = torch.randn(3, 8, dtype=dtype)
    merge_image_embeddings(
        [[span], None],
        h,
        encode_image=lambda p, i, j: align(tower(p, i, j), i, j),
        image_start=a,
        image_end=b,
        image_newline=n,
    )
    torch.testing.assert_close(
        h[0, 1:9],
        torch.stack([a, rows[0], rows[1], n, rows[2], rows[3], n, b]),
        atol=tol,
        rtol=0,
    )
    assert not h[1].any() and not h[0, [0, 9]].any()


def test_released_vision_shapes():
    with torch.device("meta"):
        tower, align = DeepSeekV41VisionTower(), DeepSeekV41Aligner()
    assert len(tower.blocks) == 32
    assert tower.patch_embed.proj.weight.shape == (1024, 588)
    assert tower.blocks[0].attn.wqkv.weight.dtype == torch.bfloat16
    assert tower.norm.weight.dtype == torch.float32
    assert align.w1.weight.shape == (5120, 9216)
    assert align.w2.weight.shape == (5120, 5120)


def test_compression():
    class Tokens:
        words = [" É ", "ｅ", "\t", " ", "", "\ufffd", "\ufffd", "X  y", "x\ny"]

        def __len__(self):
            return len(self.words)

        def decode(self, ids, skip_special_tokens):
            assert not skip_special_tokens
            return self.words[ids[0]]

        def id_to_token(self, i):
            return f"byte{i}"

    t = Tokens()
    t.backend_tokenizer = t
    m = DeepSeekV41EngramTokenizerMap.from_tokenizer(t, 6)
    assert m.token_map.tolist() == [0, 0, 1, 1, 2, 3, 4, 5, 5] and m.pad_id == 1
    with pytest.raises(ValueError):
        DeepSeekV41EngramTokenizerMap.from_tokenizer(t)


def test_hash_history():
    layout = EngramLayout.build()
    assert layout.num_embeddings == (384006168, 384016682)
    state = NgramHashState(
        DeepSeekV41EngramTokenizerMap(torch.arange(99092), 99092, 2),
        layout,
        1,
        32,
    )
    mult = [
        [76632096046245, 4839876093313, 35959672319349, 73987337458391],
        [67716810739261, 51510806800915, 30921347202721, 82619226485591],
    ]
    assert state.multipliers.tolist() == mult
    ids = torch.tensor([[7, 5, 99091, 8, 6, 10, 2, 3, 8]])
    mask = torch.tensor([[True] * 3 + [False] * 2 + [True] * 4])
    result = state(ids, 0, mask)
    assert state.cache[0, 3:5].tolist() == [-1, -1]
    for pos in range(ids.size(1)):
        for layer in range(2):
            blocked = False
            hashed = offset = 0
            expected = []
            for shift in range(4):
                blocked = blocked or pos < shift or not mask[0, pos - shift]
                hashed ^= (2 if blocked else int(ids[0, pos - shift])) * mult[
                    layer
                ][shift]
                if shift:
                    for prime in layout.primes[layer][shift - 1]:
                        expected.append(offset + hashed % prime)
                        offset += prime
            assert result[0, pos, layer].tolist() == expected
    for pos in reversed(range(9)):
        state.rollback(pos)
        state(torch.zeros_like(ids[:, pos:]), pos)
        assert torch.equal(
            state(ids[:, pos:], pos, mask[:, pos:]), result[:, pos:]
        )


@pytest.mark.parametrize("quantized", [False, True])
def test_engram_gate(quantized):
    torch.manual_seed(7)
    table = torch.randn(6, 64).to(torch.float8_e4m3fn)
    scales = torch.randint(124, 130, (6, 2), dtype=torch.uint8)
    embed = HostEmbedding(table, scales)
    ids = torch.tensor([[[1, 4], [2, 5], [3, 0]]])
    dense = (
        (
            table.float()
            * torch.exp2(scales.float() - 127).repeat_interleave(32, 1)
        )
        .bfloat16()[ids]
        .flatten(-2)
    )
    assert torch.equal(embed(ids).flatten(-2), dense)
    x = torch.randn(1, 3, 4, 32)
    mask = torch.tensor([[True, False, True]])
    w = torch.randn(160, 128) * 0.05
    source = dense.float()
    if quantized:
        w = w.to(torch.float8_e4m3fn)
        s = torch.randint(125, 129, (5, 4), dtype=torch.uint8)
        proj = BlockLinear(w, s)
        w = w.float() * torch.exp2(s.float() - 127).repeat_interleave(
            32, 0
        ).repeat_interleave(32, 1)
        groups = source.reshape(-1, 32)
        scale = 2 ** torch.ceil(torch.log2(groups.abs().amax(1, True) / 448))
        source = (
            (groups / scale).to(torch.float8_e4m3fn).float() * scale
        ).view_as(source)
    else:
        proj = BlockLinear(w)
    model = DeepSeekV41EngramModule(embed, proj, dim=32)
    model.q_weight.data.normal_()
    model.k_weight.data.normal_()
    x[:, 0, 0] = 0
    kv = F.linear(source, w).reshape(1, 3, 5, 32)
    k, v = kv[:, :, :4], kv[:, :, 4:]
    dot = (x * k * model.q_weight * model.k_weight).sum(-1) / (
        (x.square().mean(-1) + 1e-20) * (k.square().mean(-1) + 1e-20) * 32
    ).sqrt()
    gate = torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot).sigmoid()
    expected = x + v * gate.unsqueeze(-1)
    expected[:, 1] = x[:, 1]
    torch.testing.assert_close(model(x, ids, mask), expected, atol=1e-3, rtol=0)
