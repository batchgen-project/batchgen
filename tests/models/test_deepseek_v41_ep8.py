"""Check the payload and local expert ownership without an eight-GPU host."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from batchgen.models.deepseek.deepseekv41_flash import serving_ep8 as ep


@pytest.mark.parametrize("experts,k", [(48, 6), (16, 3)])
def test_rank_major_exchange(monkeypatch, experts, k):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    rows = torch.arange(16 * 8).view(16, 8).bfloat16()
    ids = torch.arange(16)[:, None] * experts // 2 + torch.arange(k)
    ids[:, -1] = 8 * experts - 1
    scales = torch.arange(16 * k).reshape(16, k).float() / 37
    packet = ep._pack(rows, ids, scales)
    assert packet.stride(0) % 8 == 0
    partials = []

    def gather(out, local):
        assert torch.equal(local.view(torch.int16), packet[2*rank:2*rank+2].view(torch.int16))
        out.copy_(packet)

    def backend(x, local, weights, *, return_lanes):
        assert not return_lanes
        assert torch.equal(x, rows) and x.is_contiguous()
        owned = ids // experts == rank
        assert torch.equal(local, torch.where(owned, ids % experts, 0))
        assert torch.equal(weights, torch.where(owned, scales, 0))
        return (x.float() * weights.sum(dim=1, keepdim=True)).bfloat16()

    def scatter(out, partial):
        assert partial.dtype == out.dtype == torch.bfloat16
        partials.append(partial)
        out.copy_(partial.chunk(8)[rank])

    backend.experts = experts
    for rank in range(8):
        comm = SimpleNamespace(
            rank=rank, world_size=8, available=True, change_state=lambda enable: nullcontext(),
            all_gather=gather, reduce_scatter=scatter,
        )
        batch = slice(2*rank, 2*rank+2)
        result = ep.routed_ep8(rows[batch], ids[batch], scales[batch], backend, comm)
        assert torch.equal(result, partials[-1][batch])
    expected = rows.float() * scales.sum(1, keepdim=True)
    torch.testing.assert_close(sum(p.float() for p in partials), expected, rtol=0.004, atol=0)


def test_capture_requires_prewarmed_symmetric_memory(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    comm = SimpleNamespace(world_size=8, available=True)
    with pytest.raises(RuntimeError, match="before graph capture"):
        ep.prewarm_ep8(comm, "cuda", 2, 5120, 6)
    ep.release_ep8(comm)
    assert not hasattr(comm, "_v41_ep8")


def test_sm90_reuses_symmetric_buffers_for_smaller_draft(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    ag = torch.empty(32, ep._columns(8, 6), dtype=torch.bfloat16)
    rs = torch.empty(32, 8, dtype=torch.bfloat16)
    comm = SimpleNamespace(
        world_size=8, rank=0, available=True,
        _v41_ep8=(ag, rs, "ep", None, None),
    )

    def gather(packet, group, out):
        assert group == "ep" and out.data_ptr() == ag.data_ptr()
        assert out.shape == (16, ep._columns(8, 3))
        out.copy_(packet.repeat(8, 1))

    def scatter(partial, group, split, out):
        assert group == "ep" and not split
        assert partial.data_ptr() == rs.data_ptr()
        assert partial.shape == (128,) and out.shape == (16,)
        out.copy_(partial[:16])

    def backend(x, ids, scales, *, return_lanes):
        return x

    backend.experts = 16
    monkeypatch.setattr(torch.ops, "symm_mem", SimpleNamespace(
        multimem_all_gather_out=gather, reduce_scatter_out=scatter,
    ))
    x = torch.arange(16).view(2, 8).bfloat16()
    ids = torch.arange(6).view(2, 3)
    result = ep.routed_ep8(x, ids, ids.float(), backend, comm)
    torch.testing.assert_close(result, x)
    ep.release_ep8(comm)
    with pytest.raises(RuntimeError, match="prewarmed"):
        ep.routed_ep8(x, ids, ids.float(), backend, comm)
