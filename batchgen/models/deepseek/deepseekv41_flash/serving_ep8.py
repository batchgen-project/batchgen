"""Rank-major decode exchange for the V4.1 backbone and draft on one stream."""

import logging

import torch

MODULE_CONTRACT = {
    "purpose": "Exchange DP rows, reduce TP partials and gather TP vocabulary shards.",
    "state_lifetime": "phase",
    "owned_mutable_state": ("comm._v41_ep8", "comm._v41_tp8", "comm._v41_warned"),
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


def _warn_fallback(comm, reason):
    if not getattr(comm, "_v41_warned", False):
        logging.getLogger(__name__).warning("V4.1 TP8 using PyNccl: %s", reason)
        comm._v41_warned = True


def _prepare_pcie(comm, group, rows, hidden, graph_widths):
    pcie_rows = max(graph_widths) if graph_widths else rows
    try:
        from flashinfer.comm import PcieIpcAllReduceWorkspace

        ws = PcieIpcAllReduceWorkspace(
            group=group, max_numel=pcie_rows * hidden, dtype=torch.bfloat16
        )
    except (ImportError, AttributeError, TypeError, RuntimeError, ValueError, OSError) as exc:
        _warn_fallback(comm, exc)
        return
    if not all(callable(getattr(ws, method, None))
               for method in ("prepare", "supports", "all_reduce", "rebind_stream", "destroy")):
        if callable(getattr(ws, "destroy", None)):
            ws.destroy()
        _warn_fallback(comm, "incompatible FlashInfer PCIe workspace")
        return
    shapes = sorted(set(graph_widths or ()) | {w for w in (1, 6, 16) if w <= pcie_rows})
    try:
        ws.prepare([(w, hidden) for w in shapes], dtype=torch.bfloat16)
    except Exception as exc:
        ws.destroy()
        raise RuntimeError(f"cannot prepare TP8 PCIe graph shapes {shapes}") from exc
    comm._v41_tp8 = ("pcie_ipc", ws)


_NVLINK_SYMM_MEM_CAPABILITIES = ((9, 0), (10, 0), (10, 3))


def prewarm_ep8(comm, device, rows, hidden, top_k, *, tp_size=1, graph_widths=None,
                vocab_size=129280):
    """Reserve symmetric buffers shared by graph, verify and draft forwards."""
    if comm is None or not comm.available or comm.world_size != 8:
        raise RuntimeError("V4.1 EP8 requires the worker's eight-rank communicator")
    capability = torch.cuda.get_device_capability(device)
    if capability not in _NVLINK_SYMM_MEM_CAPABILITIES and not (
        tp_size == 8 and capability == (12, 0)
    ):
        return None
    if hasattr(comm, "_v41_ep8") or hasattr(comm, "_v41_tp8"):
        raise RuntimeError("V4.1 EP8 workspace already allocated")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("warm V4.1 EP8 buffers before graph capture")

    # RankSyncEngine builds PyNccl with a StatelessProcessGroup. Symmetric
    # memory needs the c10d group with the same global rank ordering.
    group = torch.distributed.group.WORLD
    if group is None or group.size() != 8 or group.rank() != comm.rank:
        raise RuntimeError("V4.1 EP8 requires matching c10d and worker ranks")
    if capability == (12, 0):
        return _prepare_pcie(comm, group, rows, hidden, graph_widths)

    import torch.distributed._symmetric_memory as symm_mem

    if tp_size == 8:
        ar = symm_mem.empty((rows, hidden), device=device, dtype=torch.bfloat16)
        vocab = symm_mem.empty((rows, vocab_size), device=device, dtype=torch.bfloat16)
        aux = (
            (
                torch.cuda.Stream(device=device),
                torch.cuda.Event(),
                torch.cuda.Event(),
            )
            if torch.device(device).type == "cuda"
            else None
        )
        comm._v41_tp8 = (
            "symm_mem", ar, group.group_name, symm_mem.rendezvous(ar, group),
            vocab, symm_mem.rendezvous(vocab, group), aux,
        )
        return
    cols = _columns(hidden, top_k)
    ag = symm_mem.empty((8 * rows, cols), device=device, dtype=torch.bfloat16)
    rs = symm_mem.empty((8 * rows, hidden), device=device, dtype=torch.bfloat16)
    comm._v41_ep8 = (
        ag, rs, group.group_name, symm_mem.rendezvous(ag, group), symm_mem.rendezvous(rs, group)
    )


def rebind_tp_stream(comm):
    """Only at ordered boundaries between warmup, capture and eager execution."""
    workspace = getattr(comm, "_v41_tp8", None)
    if workspace is not None and workspace[0] == "pcie_ipc":
        workspace[1].rebind_stream()


def release_ep8(comm):
    if hasattr(comm, "_v41_ep8"):
        del comm._v41_ep8
    if hasattr(comm, "_v41_warned"):
        del comm._v41_warned
    if hasattr(comm, "_v41_tp8"):
        workspace = comm._v41_tp8
        del comm._v41_tp8
        if workspace[0] == "pcie_ipc":
            workspace[1].destroy()


def all_gather_tp_vocab(local, comm):
    """Gather contiguous BF16 shards in rank order on the current stream."""
    rows = local.view(-1, local.size(-1))
    vocab = comm.world_size * rows.size(1)
    workspace = getattr(comm, "_v41_tp8", None)
    if workspace is not None and workspace[0] == "symm_mem" and len(rows) <= len(workspace[4]):
        arena = workspace[4]
        if rows.dtype != arena.dtype or vocab != arena.size(1):
            raise ValueError("TP8 logits do not fit the prewarmed BF16 vocabulary arena")
        gathered = arena[:len(rows)].view(comm.world_size * len(rows), rows.size(1))
        torch.ops.symm_mem.multimem_all_gather_out(rows, workspace[2], gathered)
        gathered = gathered.view(comm.world_size, *rows.shape)
    else:
        gathered = rows.new_empty((comm.world_size, *rows.shape))
        with comm.change_state(enable=True):
            comm.all_gather(gathered, rows)
    # Convert and transpose in one copy into the caller-owned FP32 result.
    result = rows.new_empty((len(rows), comm.world_size, rows.size(1)), dtype=torch.float32)
    result.copy_(gathered.transpose(0, 1))
    return result.view(*local.shape[:-1], vocab)


def all_reduce_tp(x, comm, *, borrow=False):
    """Borrowers must consume the result on this stream before the next TP reduction."""
    if x.ndim not in (2, 3) or not x.is_contiguous() or x.dtype != torch.bfloat16:
        raise ValueError("TP8 expects contiguous 2D or 3D BF16 partials")
    rows = x.view(-1, x.size(-1))
    workspace = getattr(comm, "_v41_tp8", None)
    if workspace is not None:
        if workspace[0] == "symm_mem":
            _, arena, group_name = workspace[:3]
            buf = arena[:len(rows)]
            if rows.shape != buf.shape:
                raise ValueError("TP8 partials do not fit the prewarmed reduction arena")
            if rows.data_ptr() != buf.data_ptr():
                buf.copy_(rows)
            torch.ops.symm_mem.multimem_all_reduce_(buf, "sum", group_name)
            return (buf if borrow else buf.clone()).view_as(x)
        ws = workspace[1]
        if ws.supports(rows):
            return ws.all_reduce(rows).view_as(x)
        _warn_fallback(comm, f"unsupported PCIe shape {tuple(rows.shape)}")
    out = rows.clone()
    with comm.change_state(enable=True):
        comm.all_reduce(out)
    return out.view_as(x)


def tp_ar_buffer(comm, rows, dtype=torch.bfloat16):
    """Borrow the reduction input until the next collective on this stream."""
    workspace = getattr(comm, "_v41_tp8", None)
    if workspace is not None and workspace[0] == "symm_mem":
        arena = workspace[1]
        if rows <= len(arena) and dtype == arena.dtype:
            return arena[:rows]
    return None


def tp_aux_stream(comm):
    """Return pre-allocated (stream, ev_start, ev_done) for SM90 shared-expert overlap."""
    workspace = getattr(comm, "_v41_tp8", None)
    if workspace is not None and workspace[0] == "symm_mem" and len(workspace) > 6:
        return workspace[6]
    return None


def routed_tp_ep8(
    x, ids, scales, backend, comm, *, shared_partial=None, shared_ready=None, already_masked=False
):
    if not already_masked:
        ids = ids.long() - comm.rank * backend.experts
        foreign = (ids < 0) | (ids >= backend.experts)
        ids = ids.masked_fill(foreign, 0)
        scales = scales.masked_fill(foreign, 0)
    kwargs = {}
    if getattr(backend, "supports_premasked", False):
        kwargs["premasked"] = True
    ar_buf = tp_ar_buffer(comm, len(x), x.dtype)
    if already_masked and ids.dtype == torch.int32:
        kwargs["premasked_humming"] = True
        if ar_buf is not None:
            kwargs["out"] = ar_buf
    elif ar_buf is not None and getattr(backend, "supports_out", False):
        kwargs["out"] = ar_buf
    if (
        ar_buf is not None
        and shared_partial is not None
        and getattr(backend, "supports_shared_out", False)
        and (shared_ready is None or getattr(backend, "supports_shared_ready", False))
    ):
        kwargs["shared"] = shared_partial
        if shared_ready is not None:
            kwargs["shared_ready"] = shared_ready
        shared_partial = None
        shared_ready = None
    subtotal = backend(x, ids, scales, return_lanes=False, **kwargs)
    if shared_ready is not None:
        torch.cuda.current_stream(x.device).wait_event(shared_ready)
    if shared_partial is not None:
        subtotal.add_(shared_partial)
    return all_reduce_tp(subtotal, comm, borrow=True)


def routed_ep8(x, ids, scales, backend, comm):
    """One packet per token. All ranks enter with the same padded row count."""
    rows, hidden = x.shape
    k = ids.size(1)
    if x.dtype != torch.bfloat16 or hidden % 8 or scales.dtype != torch.float32:
        raise ValueError("expected aligned BF16 rows with FP32 route weights")
    if comm is None or not comm.available or comm.world_size != 8:
        raise RuntimeError("V4.1 EP8 requires the worker's eight-rank communicator")
    workspace = None
    if torch.cuda.get_device_capability(x.device) in _NVLINK_SYMM_MEM_CAPABILITIES:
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
