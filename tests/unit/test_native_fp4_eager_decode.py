"""The eager resident decode forward runs the native FP4 shard through its
fused call, never through the marlin stage functions.

Regression for the startup decode probe on B300 (starts 23 and 24): the eager
forward called ``shard.s1_fn`` on a native FP4 shard, which has no marlin
stages, so the probe failed on every rank and any decode step that ran eagerly
would have died the same way. The captured graph segment had the fused branch;
the eager forward had lost it in the port onto main.

CPU only: the shard and the communicator are fakes that record what the layer
asks of them. The fake shard deliberately has no ``s1_fn`` / ``s3_fn``.
"""

from contextlib import contextmanager

import pytest
import torch

from batchgen.distributed.device_communicators.custom_allreduce_adapter import (
    DecodeTPCommunicator,
)
from batchgen.models.moonshotai.kimi_linear.moe_tp_reshard import scatter_rows
from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import ResidentEPMXFP4MoELayer

K_LATENT = 16
TOP_K = 2
NUM_EXPERTS = 8


class FusedOnlyShard:
    K_latent = K_LATENT

    def __init__(self):
        self.calls = []

    def require_resident(self, what):
        return None

    def run_fused(self, latent, topk_ids, topk_weights):
        assert topk_ids.dtype == torch.int32
        assert topk_weights.dtype == torch.float32
        assert topk_ids.shape == topk_weights.shape == (latent.shape[0], TOP_K)
        self.calls.append(latent.shape[0])
        return latent.float() * 2.0


class RecordingComm:
    """Every rank holds identical rows, so a gather repeats the local block,
    a sum over ranks multiplies by the world size."""

    def __init__(self, world, rank):
        self.world, self.rank, self.calls = world, rank, []

    @contextmanager
    def change_state(self, enable=True):
        yield

    def all_gather(self, out, inp):
        self.calls.append("all_gather")
        out.copy_(inp.repeat((self.world,) + (1,) * (inp.dim() - 1)))

    def all_reduce(self, tensor, op=None):
        self.calls.append("all_reduce")
        tensor.mul_(self.world)

    def reduce_scatter(self, out, inp, op=None):
        self.calls.append("reduce_scatter")
        rows = out.shape[0]
        out.copy_(inp[self.rank * rows:(self.rank + 1) * rows] * self.world)


def _gate(rows):
    idx = torch.arange(rows * TOP_K, dtype=torch.int64).reshape(rows, 1, TOP_K) % NUM_EXPERTS
    weight = torch.full((rows, 1, TOP_K), 0.5)
    return idx, weight


def _layer(world, layout, comm=None):
    return ResidentEPMXFP4MoELayer(
        0, FusedOnlyShard(), torch.nn.Identity(), None, torch.nn.Identity(),
        comm=comm, world_size=world, rank=1 if world > 1 else 0,
        decode_impl="flashinfer_trtllm", moe_layout=layout,
    )


def test_single_rank_eager_decode_uses_the_fused_call():
    layer = _layer(1, "ep")
    x = torch.randn(3, K_LATENT, dtype=torch.bfloat16)
    y = layer.forward(x, lambda h: _gate(h.shape[0]))
    assert layer.shard.calls == [3]
    torch.testing.assert_close(y, (x.float() * 2.0).to(torch.bfloat16))


@pytest.mark.parametrize("layout", ["ep", "tp"])
@pytest.mark.parametrize("sharded", [False, True], ids=["unsharded", "sharded"])
def test_multi_rank_eager_decode_uses_the_fused_call_and_one_combine_collective(
    monkeypatch, layout, sharded
):
    # Unsharded up-proj consumes owned rows. Sharded up-proj consumes all group
    # rows, using one fp32 all-reduce and no return gather.
    world, ntp, rows = 4, 3, 2
    monkeypatch.setattr(ResidentEPMXFP4MoELayer, "num_tokens_per_rank", ntp)
    comm = RecordingComm(world, rank=1)
    layer = _layer(world, layout, comm)
    x_group = None
    expected_op = "reduce_scatter"
    if sharded:
        cols = K_LATENT // world
        down_proj = torch.nn.Linear(K_LATENT, cols, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            down_proj.weight.copy_(torch.eye(K_LATENT, dtype=torch.bfloat16)[:cols])
        layer.down_proj = down_proj
        layer.up_proj = torch.nn.Linear(K_LATENT, cols, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            layer.up_proj.weight.copy_(torch.eye(K_LATENT, dtype=torch.bfloat16)[:cols])
        tp_group = object()
        layer.set_latent_tp(world, comm.rank, DecodeTPCommunicator(tp_group, "cpu"))

        def reduce(tensor, group):
            assert group is tp_group
            assert tensor.shape == (world * ntp, K_LATENT)
            assert tensor.dtype == torch.float32
            comm.all_reduce(tensor)

        def unexpected_gather(*args, **kwargs):
            pytest.fail("sharded combine must not gather the reduced rows")

        monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
        monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", unexpected_gather)
        x_group = torch.randn(world + 1, K_LATENT, dtype=torch.bfloat16)
        x = scatter_rows(x_group, world, comm.rank)
        expected_rows = x_group[:, :cols]
        expected_op = "all_reduce"
    else:
        x = torch.randn(rows, K_LATENT, dtype=torch.bfloat16)
        expected_rows = x

    y = layer.forward(x, lambda h: _gate(h.shape[0]), x_group=x_group)
    assert layer.shard.calls == [world * ntp]
    assert comm.calls == ["all_gather"] * 3 + [expected_op]
    expected = (expected_rows.float() * 2.0 * world).to(torch.bfloat16)
    torch.testing.assert_close(y, expected)
