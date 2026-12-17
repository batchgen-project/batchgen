"""Integration contracts for the model-owned decode graph ladder."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.models.hy.hy_v4_flash import decode_cuda_graph as graphs
from batchgen.models.hy.hy_v4_flash.worker_runtime import FlashWorkerModel
from batchgen.models.wrappers.attention import AttnWrapperBase


def test_all_decode_segments_share_one_capture_manager(monkeypatch):
    device = torch.device("cuda")
    examples = {n: {"input_ids": SimpleNamespace(shape=(n,), ndim=1, dtype=torch.long, device=device)}
                for n in (1, 4)}
    ladder = graphs.FlashDecodeGraphs()
    forward = Mock(side_effect=lambda input_ids, regime: torch.empty((len(input_ids), 120832),
                                                                     device="meta"))
    ladder.prepare(examples, forward)
    registrations = ladder.segments
    assert set(registrations) == {"sparse", "dense"}
    for name, segment in registrations.items():
        for n in examples:
            ids = torch.arange(n)
            assert segment.get_static_input_specs(n)["input_ids"].shape == (n,)
            segment.forward(input_ids=ids)
            forward.assert_called_with(input_ids=ids, regime=name)
    with pytest.raises(RuntimeError, match="after readiness"):
        ladder.prepare(examples, forward)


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
    from batchgen.cuda_graph.graph_manager import BatchSizeBucketing, CUDAGraphManager
    ladder.prepare(examples, forward)
    manager = CUDAGraphManager(BatchSizeBucketing(sorted(examples)), device=torch.device("cuda"))
    for name, segment in ladder.segments.items():
        manager.register_segment(name, segment)
    manager.warmup_and_capture_all()
    ladder.publish(manager, 0)
    for n, regime in ((4, "sparse"), (1, "dense"), (4, "dense"), (1, "sparse")):
        ids = torch.arange(n, device="cuda") + 3
        assert torch.equal(ladder.replay(regime=regime, input_ids=ids), forward(ids, regime))
