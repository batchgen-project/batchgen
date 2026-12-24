"""CPU image prefill spans, packed text isolation and paged decode continuation."""

from types import SimpleNamespace

import pytest
import torch

from batchgen.models.hy.hy_v4.multimodal import decode_positions, image_rows
from batchgen.models.hy.hy_v4.Parallel_Strategy_Manager import (
    HyV4ParallelStrategyManager,
    _PhaseModel,
)
from batchgen.models.hy.hy_v4.processor import IMAGE_TOKEN


def payload():
    return dict(
        grid_thw=torch.tensor([[1, 4, 4]]),
        pixel_values=torch.ones((16, 3), dtype=torch.bfloat16),
        position_ids=torch.tensor([
            [0, 1, 1, 1, 1, 1, 1, 4],
            [0, 1, 1, 1, 2, 2, 2, 4],
            [0, 1, 2, 3, 1, 2, 3, 4],
        ]),
        image_token_indices=torch.arange(1, 7),
        mrope_position_delta=-3,
    )


def project(patches, grid):
    assert patches.shape == (16, 3)
    assert grid.shape == (1, 3)
    return torch.arange(12, dtype=torch.bfloat16).view(6, 2)


def test_packed_image_suffix_and_generated_history():
    data = dict(payload(), token_start=4, token_end=10)
    state = SimpleNamespace(
        prepack_mode=True, prepack_seq_lengths=[2, 6],
        position_ids=torch.tensor([0, 1, 4, 5, 6, 7, 8, 9]),
    )
    layer = SimpleNamespace(self_attn=SimpleNamespace(phase_state=state))
    model = SimpleNamespace(
        layers=[layer],
        embed_tokens=lambda ids: torch.full((len(ids), 2), -1, dtype=torch.bfloat16),
    )
    values = _PhaseModel._image_inputs(
        SimpleNamespace(model=model, vit=project),
        torch.tensor([7, 8, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, 120119, 9, 10]),
        [None, data], torch.tensor([-1, -1, 0, 0, 0, -1, -1, -1]),
    )
    embeds = values["inputs_embeds"]
    assert (embeds[:2] == -1).all() and (embeds[5:] == -1).all()
    assert embeds[2:5].tolist() == [[6, 7], [8, 9], [10, 11]]
    rope = values["rope_positions"]
    assert torch.equal(rope[:, 2:6], data["position_ids"][:, 4:])
    assert (rope[:, :2] == torch.tensor([0, 1])).all()
    assert (rope[:, -2:] == torch.tensor([5, 6])).all()


def test_padded_scatter_and_validation():
    data = payload()
    ids = torch.tensor([[120118] + [IMAGE_TOKEN] * 6 + [120119, 0]])
    types = torch.tensor([[-1] + [0] * 6 + [-1, -1]])
    embeds = torch.zeros(9, 2, dtype=torch.bfloat16)
    args = (project, embeds, ids, types, torch.arange(9), [9], [data])
    rope = image_rows(*args)
    assert torch.equal(rope[:, :8], data["position_ids"])
    assert embeds[6].tolist() == [10, 11]
    types[0, 1] = -1
    with pytest.raises(RuntimeError, match="Image token"):
        image_rows(*args)


def test_decode_reorders_compacts_and_reuses_sequence_ids():
    model = SimpleNamespace()
    manager = SimpleNamespace(model=model)
    bind = HyV4ParallelStrategyManager.configure_decode_dispatch_trace
    image = SimpleNamespace(global_idx=21, multimodal_inputs=payload())
    text = SimpleNamespace(global_idx=13)
    bind(manager, {}, [image, text], 0)
    positions = torch.tensor([19, 8])
    assert decode_positions(model, positions, [13, 21]).tolist() == [19, 5]
    assert positions.tolist() == [19, 8]
    assert decode_positions(model, positions.flip(0) + 1, [21, 13]).tolist() == [6, 20]
    assert decode_positions(model, torch.tensor([10]), [21]).tolist() == [7]
    bind(manager, {}, [SimpleNamespace(global_idx=21)], 0)
    assert decode_positions(model, positions, [21, 13]) is positions


def test_decode_graph_stages_distinct_cache_and_rotary_positions(monkeypatch):
    from batchgen.models.hy.hy_v4.decode_cuda_graph import (
        AttnWrapperBase,
        HyV4DecodeStepGraph,
    )

    state = SimpleNamespace(
        phase="decode", cur_batch=[31, 11], position_ids=torch.tensor([[8], [20]]),
        cache_seqlens=torch.tensor([9, 21]), max_seqlen=21,
        gpu_paged_kv_manager=object(), gpu_paged_kv_manager_aux=object(),
    )
    monkeypatch.setattr(AttnWrapperBase, "current_phase_state", lambda: state)
    buffers = SimpleNamespace(
        input_ids=torch.empty(4, 1, dtype=torch.long),
        positions=torch.empty(4, dtype=torch.int32),
        rope_positions=torch.empty(4, dtype=torch.int32),
        cache_seqlens=torch.empty(4, dtype=torch.int32),
        num_valid_tokens=torch.empty(1, dtype=torch.int32),
        page_table=torch.empty(4, 1), aux_page_table=torch.empty(4, 1),
    )
    graph = SimpleNamespace(
        model=SimpleNamespace(mrope_deltas={31: -3}),
        _ladder_captured=True, _graph_manager=object(),
        _require_signature=lambda *_: None, _synced_bucket=lambda _: 4,
        _aligned_page_table_slice=lambda *_: torch.ones(2, 1),
        _statics={4: buffers}, _max_pages=1, _max_aux_pages=1, index_topk=32,
    )
    assert HyV4DecodeStepGraph.begin_decode_step(graph, torch.ones(2, 1, dtype=torch.long))
    assert buffers.positions.tolist() == [8, 20, 0, 0]
    assert buffers.rope_positions.tolist() == [5, 20, 0, 0]
    assert buffers.cache_seqlens.tolist() == [9, 21, 1, 1]
    state.cur_batch = []
    assert HyV4DecodeStepGraph.begin_decode_step(graph, torch.empty(0, 1))
    assert not buffers.rope_positions.any()
