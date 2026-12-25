"""Exercise the serving boundary from packed prompts to reordered decode slots."""
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.config.config import EngineConfig
from batchgen.contracts.model_hooks import verify_model_hooks
from batchgen.contracts.phase_lifecycle import verify_phase_contract
from batchgen.models.hy import hy_v4_flash
from batchgen.models.hy.hy_v4_flash.Parallel_Strategy_Manager import HyV4FlashParallelStrategyManager
from batchgen.models.hy.hy_v4_flash.host_prefix import FlashHostPages
from batchgen.models.hy.hy_v4_flash.hy_v4_flash_initializer import plan_layout
from batchgen.models.hy.hy_v4_flash.processor import compute_mrope_positions
from batchgen.models.hy.hy_v4_flash.worker_runtime import FlashWorkerModel
from batchgen.models.hy.hy_v4_flash.wrappers import PagedFlashBatch, _prefill_positions, forward_packed
from batchgen.models.wrappers.attention import AttnWrapperBase

from .test_eager import release as _release, tiny as _tiny

release = _release
tiny = _tiny


def test_contracts():
    engine = EngineConfig()
    engine.Basic_Config.server_layout = plan_layout(SimpleNamespace(gpu_arch="hopper", world_size=1))
    manager = HyV4FlashParallelStrategyManager(engine_config=engine)
    assert verify_model_hooks(manager) == []
    assert verify_phase_contract(manager) == []


def test_no_hy_v4_imports():
    for path in Path(hy_v4_flash.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [alias.name for alias in node.names]
                if isinstance(node, ast.ImportFrom) and node.module:
                    names.append(node.module)
                assert all("hy_v4" not in name.split(".") for name in names), (path, node.lineno)


def prompt(images):
    ids = torch.tensor([7, 8] + [120118, *([120120] * 6), 120119] * images + [9])
    grid = torch.tensor([[1, 4, 4]] * images).reshape(-1, 3).long()
    xyz, delta = compute_mrope_positions(ids, grid)
    indices = (ids == 120120).nonzero().flatten()
    types = torch.full_like(ids, -1)
    types[indices] = torch.arange(images).repeat_interleave(6)
    payload = dict(position_ids=xyz, mrope_position_delta=delta, image_token_indices=indices,
                   pixel_values=torch.arange(images).repeat_interleave(16)[:, None].bfloat16(),
                   grid_thw=grid)
    return ids, types, payload if images else None


def test_packed_scatter_from_inside_image():
    ids, types, data = prompt(2)
    ids = torch.cat((torch.tensor([11, 12]), ids[5:], torch.tensor([14])))
    raw = ids.clone()
    types = torch.cat((torch.tensor([-1, -1]), types[5:], torch.tensor([-1])))
    payloads = [None, dict(data, token_start=5, token_end=len(ids) + 3)]
    positions = torch.cat((torch.arange(2), torch.arange(5, len(ids) + 3)))
    bounds = [0, 2, len(ids)]
    xyz = _prefill_positions(positions, bounds, payloads)
    assert torch.equal(xyz[:, 2:-1], data["position_ids"][:, 5:])
    assert (xyz[:, -1] == positions[-1] + data["mrope_position_delta"]).all()
    assert torch.equal(xyz[:, :2], positions[:2].expand(3, -1))
    embeds = torch.zeros(len(ids), 3072, dtype=torch.bfloat16)
    inner = SimpleNamespace(embed_tokens=lambda ids: embeds, layers=[], hc_head=lambda x: x[:, 0],
                            norm=lambda x: x)
    model = SimpleNamespace(model=inner, lm_head=torch.nn.Identity())

    def tower(patches, grid):
        assert patches.dtype == torch.bfloat16 and grid.tolist() == [[1, 4, 4]]
        return (1 + torch.arange(6)[:, None] + 10 * patches[0]).bfloat16().expand(-1, 3072)

    kwargs = dict(predecessors=None, external=None, kv_stores=[], index_rows={}, embeddings={},
                  moe_weights=None, decode=False, vision=tower, multimodal_inputs=payloads,
                  token_types=types, dense_bounds=bounds, logit_rows=torch.empty(0, dtype=torch.long))
    forward_packed(model, ids, positions, None, None, None, **kwargs)
    assert torch.equal(ids, raw)
    assert (embeds[types < 0] == 0).all()
    expected = torch.tensor([3, 4, 5, 6, 11, 12, 13, 14, 15, 16], dtype=torch.bfloat16)
    assert torch.equal(embeds[types >= 0], expected[:, None].expand(-1, 3072))
    ids[2] = 7
    with pytest.raises(RuntimeError, match="Image token"):
        forward_packed(model, ids, positions, None, None, None, **kwargs)


def test_worker_to_decode_slot_restore(tiny, monkeypatch):
    prompts = [prompt(i) for i in range(3)]
    ids, types, payloads = zip(*prompts)
    lengths = list(map(len, ids))
    cu = torch.tensor([0, *lengths]).cumsum(0).int()
    ps = SimpleNamespace(cur_batch=[0, 1, 2], prepack_seq_lengths=lengths,
                         prepack_cu_seqlens=cu, prefill_pool_batch=None)
    monkeypatch.setattr(AttnWrapperBase, "current_phase_state", lambda: ps)
    layout = SimpleNamespace(phase="prefill", attention=SimpleNamespace(group_size=1),
                             moe=SimpleNamespace(group_size=1))
    phase = SimpleNamespace(config=tiny, model=torch.nn.Identity(), device=torch.device("cpu"),
                            layout=layout, forward=Mock(), rank=0)
    host = FlashHostPages.create(3, 64, [0, 2], 1, 0)
    view = SimpleNamespace(build_page_table=lambda sids: [[2-sid] for sid in sids])
    owner = SimpleNamespace(rank=0, world_size=1, host_pages=host,
                            core_engine=SimpleNamespace(host_paged_kv_worker_view=view),
                            engine_config=SimpleNamespace(Basic_Config=SimpleNamespace(kv_dtype="bf16")))
    worker = FlashWorkerModel(owner, phase)
    worker.run_prefill_model_pass(torch.cat(ids), cu[1:]-1, multimodal_inputs=payloads,
                                  token_types=torch.cat(types))
    packed = phase.forward.call_args.kwargs
    assert torch.equal(packed["positions"], torch.cat([torch.arange(n) for n in lengths]))
    assert torch.equal(packed["rope_positions"], torch.cat([
        torch.arange(lengths[0]).expand(3, -1), payloads[1]["position_ids"], payloads[2]["position_ids"]
    ], dim=1))
    assert host.mrope_position_delta.tolist() == [-6, -3, 0]
    layout.phase = "decode"
    worker.widths = (3,)
    worker.free_pages = [0, 1, 2]
    worker.group_table = torch.zeros(3, 1, dtype=torch.int32)
    kv = [torch.zeros(3, 64, tiny.compressed_kv_dim, dtype=torch.bfloat16) for _ in tiny.layer_types]
    state = worker.state = PagedFlashBatch(tiny, kv, 3, 3, "cpu")
    address = state.mrope_position_delta.data_ptr()
    worker.restore_decode_rows([2, 0, 1], [19, 3, 11])
    assert state.history.device.tolist() == [[120119, 9], [8, 9], [120119, 9]]
    slots = torch.tensor([0, 1, 2, -1], dtype=torch.int32)
    pos = torch.tensor([3, 11, 19, -1], dtype=torch.int32)
    table = torch.zeros(4, 1, dtype=torch.int32)
    for pool in state.pools.values():
        monkeypatch.setattr(pool, "bind_decode", Mock())
    state.decode(phase, input_ids=torch.ones(4).long(), positions=pos, slots=slots,
                 state_slots=torch.tensor([1, 2, 0, -1]), block_table=table, group_table=table,
                 kv_slots=pos, regime="dense")
    decoded = phase.forward.call_args.kwargs
    assert decoded["positions"].tolist() == [3, 11, 19, -1]
    assert decoded["rope_positions"].tolist() == [3, 8, 13, -1]
    for pool in state.pools.values():
        assert pool.bind_decode.call_args.args[0] is pos
        assert pool.bind_decode.call_args.kwargs["rope_positions"] is decoded["rope_positions"]
    worker.retire_decode_rows([])
    worker.restore_decode_rows([0], [3])
    assert state.mrope_position_delta.data_ptr() == address
    assert state.mrope_position_delta[0] == 0
