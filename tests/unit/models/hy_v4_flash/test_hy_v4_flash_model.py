"""Integration contracts for the model-owned decode graph ladder."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.models.hy.hy_v4_flash import decode_cuda_graph as graphs
from batchgen.models.hy.hy_v4_flash.worker_runtime import FlashWorkerModel
from batchgen.models.wrappers.attention import AttnWrapperBase


def test_all_decode_segments_share_one_capture_manager(monkeypatch):
    manager = Mock()
    factory = Mock(return_value=manager)
    monkeypatch.setattr(graphs, "CUDAGraphManager", factory)
    device = torch.device("cuda")
    examples = {n: {"input_ids": SimpleNamespace(shape=(n,), ndim=1, dtype=torch.long, device=device)}
                for n in (1, 4)}
    ladder = graphs.FlashDecodeGraphs()
    forward = Mock(side_effect=lambda input_ids, regime: torch.empty((len(input_ids), 120832),
                                                                     device="meta"))
    ladder.capture(examples, forward)
    factory.assert_called_once()
    manager.warmup_and_capture_all.assert_called_once()
    registrations = {name: segment for (name, segment), _ in manager.register_segment.call_args_list}
    assert set(registrations) == {"sparse", "dense"}
    for name, segment in registrations.items():
        for n in examples:
            ids = torch.arange(n)
            assert segment.get_static_input_specs(n)["input_ids"].shape == (n,)
            segment.forward(input_ids=ids)
            forward.assert_called_with(input_ids=ids, regime=name)
    with pytest.raises(RuntimeError, match="after readiness"):
        ladder.capture(examples, forward)


def test_worker_replays_selected_graph_with_only_live_outputs(monkeypatch):
    shape = SimpleNamespace(index_topk=2048, compressed_kv_dim=576)
    phase = SimpleNamespace(model=torch.nn.Identity(), config=shape, device=torch.device("cpu"),
                            layout=SimpleNamespace(phase="decode"))
    basic = SimpleNamespace(enable_cuda_graphs=True, kv_dtype="bfloat16")
    owner = SimpleNamespace(engine_config=SimpleNamespace(Basic_Config=basic), world_size=1, graphs=Mock())
    model = FlashWorkerModel(owner, phase)
    model.free_pages = []
    model.widths = (1, 2, 4)
    model.group_table = torch.zeros(4, 10, dtype=torch.int32)
    model.seq_lengths = torch.tensor([2047, 7, 11, 0], dtype=torch.int32)
    model.bound = {i: SimpleNamespace(slot=i, length=int(model.seq_lengths[i]), pages=list(range(10)),
                                      shared_keys=[None] * 10)
                   for i in range(3)}
    table = torch.zeros(3, 34, dtype=torch.int32)
    model.kv_manager = SimpleNamespace(get_cuda_graph_page_table_storage=lambda: table,
                                       get_cuda_graph_page_table=lambda: table,
                                       config=SimpleNamespace(page_size_tokens=64),
                                       _gpu_page_table_manager=SimpleNamespace(seq_id_to_slot={i: i for i in range(3)}))
    view = SimpleNamespace(build_page_table=lambda sids: [list(range(34)) for _ in sids])
    monkeypatch.setattr(model, "_host", lambda: (view, SimpleNamespace(page_tokens=64)))
    state = SimpleNamespace(kv_append_callback=None)
    monkeypatch.setattr(AttnWrapperBase, "current_phase_state", lambda: state)
    owner.graphs.replay.side_effect = lambda **kw: kw["input_ids"][:, None].float()
    for sids, positions, regime, width in (([0, 1, 2], [2047, 7, 11], "dense", 4),
                                           ([0, 1], [2048, 7], "sparse", 2),
                                           ([], [], "dense", 1)):
        state.cur_batch = sids
        state.position_ids = torch.tensor(positions, dtype=torch.int32)
        state.max_seqlen = max(positions, default=-1) + 1
        inputs = torch.arange(len(sids)).view(-1, 1)
        out = model(inputs).logits
        args = owner.graphs.replay.call_args.kwargs
        assert (args["regime"], len(args["input_ids"])) == (regime, width)
        assert (args["positions"][len(sids):] == -1).all()
        assert torch.equal(out, inputs.float().unsqueeze(1))
        if regime == "sparse":
            assert args["positions"].tolist() == [2048, -1]
            assert args["host_pages"][1] == -1


def _check_gloo_decode_shape(rank, rendezvous):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        phase = SimpleNamespace(model=torch.nn.Identity(), config=SimpleNamespace(index_topk=2048, compressed_kv_dim=576),
                                device=torch.device("cpu"))
        engine = SimpleNamespace(Basic_Config=SimpleNamespace(kv_dtype="bfloat16"))
        worker = FlashWorkerModel(SimpleNamespace(world_size=2, engine_config=engine), phase)
        worker.widths = (1, 2, 4, 8)
        worker.decode_gloo = dist.new_group(backend="gloo")
        worker.step_maxima = torch.empty(2, dtype=torch.int64)
        for left, right, expected in (((0, 0), (3, 2048), (4, "dense")),
                                      ((5, 4), (1, 2049), (8, "sparse")),
                                      ((0, 0), (0, 0), (1, "dense"))):
            worker.mark_decode_boundary()
            assert worker._decode_shape(*(left, right)[rank]) == expected
        # Steady step after (0, 0) / (3, 2048) advances to sparse without Gloo.
        worker.mark_decode_boundary()
        assert worker._decode_shape(*((0, 0), (3, 2048))[rank]) == (4, "dense")
        assert worker._decode_shape(*((0, 0), (3, 2049))[rank]) == (4, "sparse")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_two_ranks_agree_on_bucket_and_context(tmp_path):
    torch.multiprocessing.spawn(_check_gloo_decode_shape,
                                args=((tmp_path / "gloo-store").as_uri(),), nprocs=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture requires a GPU")
def test_replay_alternating_cuda_graphs():
    examples = {n: {"input_ids": torch.zeros(n, device="cuda", dtype=torch.long)} for n in (1, 4)}
    ladder = graphs.FlashDecodeGraphs()
    def forward(input_ids, regime):
        shift = 1 if regime == "dense" else 2
        return (input_ids.float()[:, None] + shift).expand(-1, 120832)
    ladder.capture(examples, forward)
    for n, regime in ((4, "sparse"), (1, "dense"), (4, "dense"), (1, "sparse")):
        ids = torch.arange(n, device="cuda") + 3
        assert torch.equal(ladder.replay(regime=regime, input_ids=ids), forward(ids, regime))
