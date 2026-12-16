"""Rank-major decode exchange for the V4.1 backbone and draft on one stream."""

import torch

MODULE_CONTRACT = {
    "purpose": "Gather token rows and reduce expert subtotals to the source rank.",
    "state_lifetime": "phase",
    "owned_mutable_state": ("comm._v41_ep8",),
    "allowed_collaborators": ("batchgen_kernels.triton.dsv41_microops",),
}


def _columns(hidden, top_k):
    # BF16 packet with two FP32 fields per route. Align each row to 16 bytes.
    return (hidden + 4 * top_k + 7) // 8 * 8


def _pack(x, ids, scales):
    rows, hidden = x.shape
    k = ids.size(1)
    packet = x.new_empty((rows, _columns(hidden, k)))
    if x.is_cuda:
        from batchgen_kernels.triton.dsv41_microops import dsv41_ep8_pack

        return dsv41_ep8_pack(x, ids, scales, packet)
    packet[:, :hidden].copy_(x)
    meta = packet[:, hidden:].view(torch.float32)
    meta[:, :k].copy_(ids)
    meta[:, k:2*k].copy_(scales)
    meta[:, 2*k:].zero_()
    return packet


def _local(packet, hidden, k, rank, experts):
    if packet.is_cuda:
        from batchgen_kernels.triton.dsv41_microops import dsv41_ep8_local

        return dsv41_ep8_local(packet, hidden, k, rank, experts)
    meta = packet[:, hidden:].view(torch.float32)
    local = meta[:, :k].long() - rank * experts
    foreign = (local < 0) | (local >= experts)
    return (
        packet[:, :hidden].contiguous(),
        local.masked_fill_(foreign, 0),
        meta[:, k:2*k].masked_fill(foreign, 0),
    )


def prewarm_ep8(comm, device, rows, hidden, top_k):
    """Reserve one symmetric arena shared by graph, verify and draft forwards."""
    if comm is None or not comm.available or comm.world_size != 8:
        raise RuntimeError("V4.1 EP8 requires the worker's eight-rank communicator")
    if torch.cuda.get_device_capability(device) != (9, 0):
        return None
    cols = _columns(hidden, top_k)
    if hasattr(comm, "_v41_ep8"):
        raise RuntimeError("V4.1 EP8 workspace already allocated")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("warm V4.1 EP8 buffers before graph capture")
    import torch.distributed._symmetric_memory as symm_mem

    # RankSyncEngine builds PyNccl with a StatelessProcessGroup. Symmetric
    # memory needs the c10d group with the same global rank ordering.
    group = torch.distributed.group.WORLD
    if group is None or group.size() != 8 or group.rank() != comm.rank:
        raise RuntimeError("V4.1 EP8 requires matching c10d and worker ranks")
    ag = symm_mem.empty((8 * rows, cols), device=device, dtype=torch.bfloat16)
    rs = symm_mem.empty((8 * rows, hidden), device=device, dtype=torch.bfloat16)
    comm._v41_ep8 = (
        ag, rs, group.group_name, symm_mem.rendezvous(ag, group), symm_mem.rendezvous(rs, group)
    )


def release_ep8(comm):
    if hasattr(comm, "_v41_ep8"):
        del comm._v41_ep8


def routed_ep8(x, ids, scales, backend, comm):
    """One packet per token. All ranks enter with the same padded row count."""
    rows, hidden = x.shape
    k = ids.size(1)
    if x.dtype != torch.bfloat16 or hidden % 8 or scales.dtype != torch.float32:
        raise ValueError("expected aligned BF16 rows with FP32 route weights")
    if comm is None or not comm.available or comm.world_size != 8:
        raise RuntimeError("V4.1 EP8 requires the worker's eight-rank communicator")
    workspace = None
    if torch.cuda.get_device_capability(x.device) == (9, 0):
        workspace = getattr(comm, "_v41_ep8", None)
        if workspace is None or rows * 8 > len(workspace[1]):
            raise RuntimeError("V4.1 EP8 exceeds prewarmed symmetric memory")
    packet = _pack(x, ids, scales)
    if workspace is None:
        gathered = packet.new_empty((8 * rows, packet.size(1)))
        with comm.change_state(enable=True):
            comm.all_gather(gathered, packet)
    else:
        gathered = workspace[0].view(-1)[:8 * packet.numel()].view(-1, packet.size(1))
        torch.ops.symm_mem.multimem_all_gather_out(packet, workspace[2], gathered)

    args = _local(gathered, hidden, k, comm.rank, backend.experts)
    subtotal = backend(*args, return_lanes=False)
    result = x.new_empty(x.shape)
    if workspace is None:
        with comm.change_state(enable=True):
            comm.reduce_scatter(result, subtotal.contiguous())
    else:
        rs = workspace[1][:8*rows]
        rs.copy_(subtotal)
        torch.ops.symm_mem.reduce_scatter_out(
            rs.view(-1), workspace[2], False, result.view(-1)
        )
    return result
