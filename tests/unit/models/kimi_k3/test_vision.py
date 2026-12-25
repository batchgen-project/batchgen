# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0

"""CPU numerical checks and full-checkpoint meta tests for Kimi image prefill."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from batchgen.models.moonshotai.kimi_linear.k3 import vision
from batchgen.models.moonshotai.kimi_linear.k3.vision import (
    MEDIA_PAD_ID,
    KimiK3VisionTower,
    MoonViTV2Config,
    scatter_vision_embeddings,
)

_ASSETS = Path(vision.__file__).parents[2] / "kimi_k3" / "assets"
_RELEASED = json.loads((_ASSETS / "config.json").read_text())["vision_config"]
_SMALL = MoonViTV2Config(
    vt_hidden_size=8,
    vt_intermediate_size=12,
    vt_num_attention_heads=2,
    qkv_hidden_size=16,
    patch_size=2,
    init_pos_emb_height=4,
    init_pos_emb_width=4,
    mm_hidden_size=8,
    text_hidden_size=13,
)


@pytest.fixture(autouse=True)
def _fixed_cpu_weights():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(47)
        yield


def test_config_requires_every_checkpoint_operator_and_dimension():
    cfg = MoonViTV2Config.from_hf_dict(_RELEASED)
    assert cfg.head_dim == 128
    assert cfg.merge_kernel_size == (2, 2)
    for field in _RELEASED:
        missing = dict(_RELEASED)
        del missing[field]
        with pytest.raises(ValueError, match=field):
            MoonViTV2Config.from_hf_dict(missing)
        with pytest.raises(ValueError, match=field):
            MoonViTV2Config.from_hf_dict({**_RELEASED, field: None})
    for field, value in (("linear_bias", 0), ("patch_size", 14.0),
                         ("merge_kernel_size", [2, 2.0]), ("extra", True)):
        with pytest.raises(ValueError, match=field):
            MoonViTV2Config.from_hf_dict({**_RELEASED, field: value})
    with pytest.raises(ValueError, match="qkv_hidden_size"):
        replace(_SMALL, qkv_hidden_size=12)
    with pytest.raises(ValueError, match="mm_hidden_size"):
        replace(_SMALL, mm_hidden_size=4)


def test_full_depth_meta_forward_and_strict_checkpoint_loading():
    tower = KimiK3VisionTower(_RELEASED, device="meta")
    weights = tower.state_dict()
    assert len(weights) == 168
    assert sum(t.nbytes for t in weights.values()) == 894_717_952
    assert all(t.dtype == torch.bfloat16 and t.is_meta for t in weights.values())
    tower.load_hf_weights(weights, assign=True)
    grid = torch.tensor([[1, 2, 4], [1, 2, 2]])
    patches = torch.empty(12, 3, 14, 14, device="meta", dtype=torch.bfloat16)
    output = tower(patches, grid)
    assert output.shape == (3, 7168)
    assert output.dtype == torch.bfloat16 and output.is_meta

    key = "vision_tower.encoder.blocks.26.wqkv.weight"
    assert weights[key].shape == (4608, 1024)
    with pytest.raises(ValueError, match="missing"):
        tower.load_hf_weights({k: v for k, v in weights.items() if k != key}, assign=True)
    with pytest.raises(ValueError, match="extra"):
        tower.load_hf_weights({**weights, "mm_projector.unused": weights[key]}, assign=True)
    with pytest.raises(ValueError, match="shape"):
        tower.load_hf_weights({**weights, key: weights[key].T}, assign=True)
    with pytest.raises(ValueError, match="BF16"):
        tower.load_hf_weights({**weights, key: weights[key].float()}, assign=True)


def test_weight_assignment_and_copy():
    cfg = replace(_SMALL, vt_num_hidden_layers=1)
    source = KimiK3VisionTower(cfg).state_dict()
    target = KimiK3VisionTower(cfg, device="meta")
    with pytest.raises(ValueError, match="assign=True"):
        target.load_hf_weights(source)
    target.load_hf_weights(source, assign=True)
    copied = KimiK3VisionTower(cfg)
    copied.load_hf_weights(source)
    for name, original in source.items():
        assert target.state_dict()[name].data_ptr() == original.data_ptr()
        clone = copied.state_dict()[name]
        assert clone.data_ptr() != original.data_ptr()
        torch.testing.assert_close(clone, original, rtol=0, atol=0)


def test_worker_initializer_preserves_tower_shapes_only_inside_construction():
    # The worker patch mutates torch.nn process-wide. Isolate it from pytest.
    script = """
import torch
from batchgen.runtime.utils import config_torch_module_initializer
from batchgen.models.moonshotai.kimi_linear.k3.vision import KimiK3VisionTower, MoonViTV2Config

config_torch_module_initializer()
assert torch.nn.Linear(8, 8).weight.shape == (1,)
tower = KimiK3VisionTower(MoonViTV2Config(), device="meta")
weights = tower.state_dict()
assert len(weights) == 168 and sum(t.nbytes for t in weights.values()) == 894_717_952
assert torch.nn.Linear(8, 8).weight.shape == (1,)
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True)


@torch.inference_mode()
def test_small_width_all_layers_keep_images_independent():
    tower = KimiK3VisionTower(_SMALL)
    assert len(tower.vision_tower.encoder.blocks) == 27
    pixels = torch.randn(12, 3, 2, 2, dtype=torch.bfloat16)
    grids = torch.tensor([[1, 2, 4], [1, 2, 2]])
    result = tower(pixels, grids)
    assert result.shape == (3, 13) and result.dtype == torch.bfloat16
    assert torch.isfinite(result).all() and result.abs().sum() > 0
    independent = torch.cat((tower(pixels[:8], grids[:1]), tower(pixels[8:], grids[1:])))
    torch.testing.assert_close(result, independent)


@torch.inference_mode()
def test_interpolated_position_merge_order_and_projector_fp32_norm():
    cfg = replace(_SMALL, vt_num_hidden_layers=1)
    tower = KimiK3VisionTower(cfg)
    enc, proj = tower.vision_tower, tower.mm_projector
    block = enc.encoder.blocks[0]
    # Suppress both residual branches to expose position interpolation and
    # the exact order in which neighboring patches enter the first linear.
    block.wo.weight.zero_()
    block.mlp.fc1.weight.zero_()
    pos = enc.patch_embed.pos_emb.weight.normal_()
    proj.post_norm.weight.uniform_(0.5, 1.5)
    pixels = torch.zeros(8, 3, 2, 2, dtype=torch.bfloat16)
    merged = enc(pixels, torch.tensor([[1, 2, 4]]))
    assert merged.shape == (2, 4, 8)
    resized = (pos[::2].float() + pos[1::2].float()).mul(0.5).bfloat16()
    normalized = F.rms_norm(resized.float(), (8,), eps=1e-5).bfloat16()
    order = torch.tensor([[0, 1, 4, 5], [2, 3, 6, 7]])
    expected = normalized.flatten(0, 1)[order]
    torch.testing.assert_close(merged, expected, atol=0, rtol=0)
    x = F.linear(F.gelu(F.linear(expected.flatten(1), proj.proj[0].weight)), proj.proj[2].weight)
    expected = F.rms_norm(x.float(), (13,), proj.post_norm.weight.float(), 1e-5)
    torch.testing.assert_close(proj(merged), expected.bfloat16(), atol=0, rtol=0)


def test_rope_alternates_columns_and_rows_for_each_frequency():
    x = torch.arange(64, dtype=torch.bfloat16).reshape(4, 2, 8)
    angles = torch.tensor([
        [0, 0, 0, 0], [1, 0, 0.01, 0], [0, 1, 0, 0.01], [1, 1, 0.01, 0.01],
    ]).unsqueeze(1)
    a, b = x.float()[..., ::2], x.float()[..., 1::2]
    ref = torch.stack((a * angles.cos() - b * angles.sin(),
                       b * angles.cos() + a * angles.sin()), dim=-1)
    actual = vision._rotate(x, vision._rope_2d(2, 2, 8, x.device))
    torch.testing.assert_close(actual, ref.flatten(-2).bfloat16(), atol=0, rtol=0)


@torch.inference_mode()
def test_block_against_explicit_bidirectional_attention():
    block = vision._Block(_SMALL)
    x = torch.randn(8, 8, dtype=torch.bfloat16)
    phases = vision._rope_2d(2, 4, 8, x.device)

    def norm(x, layer):
        return F.rms_norm(x.float(), (8,), layer.weight.float(), 1e-5).bfloat16()

    qkv = F.linear(norm(x, block.norm0), block.wqkv.weight)
    q, k, v = (item.reshape(8, 2, 8) for item in qkv.chunk(3, dim=-1))
    q, k = (vision._rotate(item, phases).float().transpose(0, 1) for item in (q, k))
    probabilities = (q @ k.transpose(-1, -2) / 8**0.5).softmax(dim=-1)
    attended = (probabilities @ v.transpose(0, 1).float()).transpose(0, 1)
    hidden = x + F.linear(attended.bfloat16().flatten(1), block.wo.weight)
    inner = F.linear(norm(hidden, block.norm1), block.mlp.fc0.weight)
    ref = hidden + F.linear(F.gelu(inner, approximate="tanh"), block.mlp.fc1.weight)
    torch.testing.assert_close(block(x, phases), ref, rtol=0.01, atol=0.01)


def test_reject_invalid_pixels_and_grids():
    tower = KimiK3VisionTower(_SMALL, device="meta")
    x = torch.empty(4, 3, 2, 2, dtype=torch.bfloat16, device="meta")
    grid = torch.tensor([[1, 2, 2]])
    for bad in (grid[:0], grid[0], grid.float(), grid.to("meta"),
                torch.tensor([[2, 2, 2]]), torch.tensor([[1, 1, 4]])):
        with pytest.raises(ValueError, match="grid_thw"):
            tower(x, bad)
    for bad in (x[:3], x.float(), x[:, :2], x[:, :, :1, :1]):
        with pytest.raises(ValueError, match="patch_size"):
            tower(bad, grid)


def _payload():
    return {
        "image_token_indices": torch.tensor([1, 2, 3, 6, 7]),
        "grid_thw": torch.tensor([[1, 2, 6], [1, 4, 2]]),
        "pixel_values": torch.arange(20, dtype=torch.bfloat16).view(20, 1, 1, 1).expand(-1, 3, 2, 2),
    }


def _project(pixels, grid):
    assert len(grid) == 1 and len(pixels) == grid.prod()
    return pixels[::4, 0, 0, 0, None].expand(-1, 2)


_TYPES = torch.tensor([-1, 0, 0, 0, -1, -1, 1, 1, -1, -1, -1])
_IDS = torch.where(_TYPES >= 0, MEDIA_PAD_ID, 1)
_ROWS = torch.tensor([-1, 0, 4, 8, -1, -1, 12, 16, -1, -1, -1], dtype=torch.bfloat16)


@pytest.mark.parametrize("start,end", [(0, 2), (2, 7), (4, 6), (7, 9), (9, 11)])
def test_scatter_chunk_and_generated_history(start, end):
    payload = dict(_payload(), token_start=start, token_end=end)
    embeddings = torch.full((end - start, 2), -1, dtype=torch.bfloat16)
    calls = []

    def tower(pixels, grid):
        calls.append(len(pixels))
        return _project(pixels, grid)

    out = scatter_vision_embeddings(
        tower, embeddings, _IDS[start:end], _TYPES[start:end], [end - start], [payload]
    )
    assert out is embeddings
    assert calls == [size for i, size in enumerate((12, 8)) if i in _TYPES[start:end]]
    torch.testing.assert_close(out, _ROWS[start:end, None].expand(-1, 2))


def test_scatter_mixed_packed_and_right_padded_rows():
    ids = torch.cat((_IDS[8:10], _IDS[:9]))
    types = torch.cat((_TYPES[8:10], _TYPES[:9]))
    packed = torch.full((1, len(ids), 2), -1, dtype=torch.bfloat16)
    result = scatter_vision_embeddings(
        _project, packed, ids, types, torch.tensor([2, 9]), [None, _payload()]
    )
    torch.testing.assert_close(result[0, 2:], _ROWS[:9, None].expand(-1, 2))
    assert (result[0, :2] == -1).all()
    cropped = dict(_payload(), token_start=6, token_end=8)
    padded = torch.full((2, 4, 2), -1, dtype=torch.bfloat16)
    result = scatter_vision_embeddings(
        _project, padded, _IDS[6:10].expand(2, -1), _TYPES[6:10].expand(2, -1),
        [4, 4], [cropped, cropped]
    )
    torch.testing.assert_close(result, _ROWS[6:10, None].expand(2, -1, 2))


def test_async_alignment_branch_never_reads_a_device_boolean():
    # Exercise the CUDA branch using CPU storage. A Python truth test on the
    # alignment reduction would introduce a device synchronization on CUDA.
    class NoScalarRead(torch.Tensor):
        @property
        def is_cuda(self):
            return True

        def __bool__(self):
            raise AssertionError("alignment escaped to the host")

    ids = _IDS.as_subclass(NoScalarRead)
    embeds = torch.full((len(ids), 2), -1, dtype=torch.bfloat16)
    scatter_vision_embeddings(_project, embeds, ids, _TYPES, [len(ids)], [_payload()])
    torch.testing.assert_close(embeds, _ROWS[:, None].expand(-1, 2))
    with pytest.raises(RuntimeError, match="media_pad"):
        scatter_vision_embeddings(_project, embeds, ids + 1, _TYPES, [len(ids)], [_payload()])


def test_scatter_fails_closed_on_misalignment_and_malformed_metadata():
    def scatter(*, ids=_IDS, types=_TYPES, payload=None, tower=_project, lengths=None):
        embeds = torch.zeros(len(ids), 2, dtype=torch.bfloat16)
        if lengths is None:
            lengths = [len(ids)]
        return scatter_vision_embeddings(tower, embeds, ids, types, lengths, [payload])

    with pytest.raises(ValueError, match="media_pad"):
        scatter()
    with pytest.raises(ValueError, match="media_pad"):
        scatter(ids=_IDS.roll(1), payload=_payload())
    with pytest.raises(ValueError, match="token_types"):
        scatter(types=_TYPES.clamp_max(0), payload=_payload())
    with pytest.raises(ValueError, match="token_types"):
        scatter(types=None, payload=_payload())
    with pytest.raises(ValueError, match="tower"):
        scatter(tower=None, payload=_payload())
    for lengths in (torch.tensor([len(_IDS) + 0.5]), torch.tensor([len(_IDS)], device="meta")):
        with pytest.raises(ValueError, match="CPU integer vector"):
            scatter(payload=_payload(), lengths=lengths)
    for bad in ({"token_start": 1}, {"token_start": 1, "token_end": 3}, {"type": "video"},
                {"image_token_indices": torch.tensor([1, 2, 4, 6, 7])},
                {"image_token_indices": torch.tensor([1, 2, 3, 3, 4])},
                {"image_token_indices": torch.tensor([1, 2, 3, 6, 11])},
                {"image_token_indices": torch.arange(5, device="meta")}):
        with pytest.raises(ValueError):
            scatter(payload={**_payload(), **bad})
    for projected in (None, torch.zeros(3, 2), torch.zeros(1, 2, dtype=torch.bfloat16)):
        with pytest.raises(ValueError, match="Projected"):
            scatter(tower=lambda *args, value=projected: value, payload=_payload())
