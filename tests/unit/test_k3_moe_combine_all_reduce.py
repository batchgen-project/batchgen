"""CPU contracts for the rank-major fp32 combine in sharded K3 decode."""

from types import SimpleNamespace

import pytest
import torch

from batchgen.distributed.device_communicators.custom_allreduce_adapter import (
    DecodeTPCommunicator,
)
from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import ResidentEPMXFP4MoELayer


@pytest.mark.parametrize("group_size,world_size,rows_per_rank", [
    (2, 2, 3),
    (8, 8, 1),
    (8, 8, 4),
    (4, 8, 3),
])
def test_sharded_fp32_all_reduce_matches_reduce_scatter_then_gather(
    monkeypatch, group_size, world_size, rows_per_rank
):
    """Match simulated fp32 sums at rtol=1e-5 and atol=2e-6 before the bf16 cast."""
    partials = torch.randn(
        (world_size, world_size * rows_per_rank, 3584),
        generator=torch.Generator().manual_seed(31),
        dtype=torch.float32,
    )
    # Simulate the old RS by independently summing the row shard of each
    # destination rank, then the return AG by concatenating each group's shards.
    shards = [
        chunk.sum(dim=0) for chunk in partials.split(rows_per_rank, dim=1)
    ]
    calls = []
    group = object()
    comm = DecodeTPCommunicator(group, torch.device("cpu"))

    def all_reduce(tensor, *, group):
        rank = len(calls)
        calls.append(group)
        assert tensor.dtype == torch.float32
        assert tensor.is_contiguous()
        assert torch.equal(tensor, partials[rank])
        # Model a different fp32 addition order from the old RS.
        tensor.copy_(partials.flip((0,)).sum(dim=0))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    for rank, partial in enumerate(partials):
        layer = ResidentEPMXFP4MoELayer(
            0, SimpleNamespace(), None, None, None, world_size=world_size, rank=rank
        )
        layer.set_latent_tp(group_size, rank % group_size, comm)
        start = rank // group_size * group_size
        expected = torch.cat(shards[start : start + group_size], dim=0)
        actual = layer._reduce_sharded_latent(partial.clone(), rows_per_rank)
        assert actual.dtype == torch.float32
        assert actual.shape == (group_size * rows_per_rank, 3584)
        assert torch.allclose(actual, expected, rtol=1e-5, atol=2e-6)
    assert calls == [group] * world_size


def test_sharded_combine_uses_custom_all_reduce_return_tensor(monkeypatch):
    partial = torch.ones((8, 3584), dtype=torch.float32)
    reduced = torch.full_like(partial, 8)
    calls = []

    def custom_reduce(tensor):
        calls.append(tensor)
        return reduced

    def unexpected_nccl(*args, **kwargs):
        pytest.fail("eligible fp32 partials should use custom all-reduce")

    monkeypatch.setattr(torch.distributed, "all_reduce", unexpected_nccl)
    comm = DecodeTPCommunicator(object(), torch.device("cpu"))
    comm.custom_allreduce = SimpleNamespace(
        should_use=lambda tensor: tensor is partial,
        all_reduce=custom_reduce,
    )
    layer = ResidentEPMXFP4MoELayer(
        0, SimpleNamespace(), None, None, None, world_size=8, rank=3
    )
    layer.set_latent_tp(8, 3, comm)

    actual = layer._reduce_sharded_latent(partial, 1)

    assert len(calls) == 1 and calls[0] is partial
    assert torch.equal(actual, reduced)
    assert torch.equal(partial, torch.ones_like(partial))
