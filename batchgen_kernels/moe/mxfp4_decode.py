"""Prepared SM100-family MXFP4 decode over the tile-128 shuffled expert store."""

from __future__ import annotations

import logging

import torch

from batchgen_kernels import load_extension


def _check_blackwell(device):
    dev = torch.device(device)
    if dev.type != "cuda" or torch.cuda.get_device_capability(dev) not in (
        (10, 0),
        (10, 3),
    ):
        raise NotImplementedError(
            "BatchGen MXFP4 decode requires SM100 or SM103"
        )
    return dev


def create_workspace(
    device, *, num_experts, top_k, hidden, inter, max_tokens
):
    """Allocate reusable decode scratch shared across sequential MoE layers."""
    dev = _check_blackwell(device)
    ext = load_extension(
        "batchgen_kernels.moe._C_mxfp4_decode_sm100", allow_dev_jit=False
    )
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    return ext.Workspace(index, num_experts, top_k, hidden, inter, max_tokens)


def prepare(
    g1_w,
    g1_s,
    g2_w,
    g2_s,
    *,
    num_experts,
    top_k,
    expert_start,
    max_tokens,
    workspace=None,
):
    """Own the weight maps and scratch for one serial stream of decode calls.

    Keep the plan alive through graph replay. Use run for a serial launch, or
    route(ids) followed once by run_routed with the same unmodified IDs. When
    streams differ the caller orders the pair with an event. Independent
    concurrent calls require separate scratch, including across layer plans.
    """
    _check_blackwell(g1_w.device)
    ext = load_extension(
        "batchgen_kernels.moe._C_mxfp4_decode_sm100", allow_dev_jit=False
    )
    return ext.Plan(
        g1_w,
        g1_s,
        g2_w,
        g2_s,
        num_experts,
        top_k,
        expert_start,
        max_tokens,
        workspace,
    )


def _multicast_storage(group, device, size):
    """Vote after allocation and before entering the collective rendezvous."""
    import torch.distributed as dist

    from batchgen_kernels.common.peer_storage import NvlinkUnavailable, _collect

    local = handle = None
    group = dist.group.WORLD if group is None else group

    def allocate(dedicated=False):
        nonlocal local
        import torch.distributed._symmetric_memory as symm

        if not dedicated and callable(getattr(symm, "empty", None)):
            local = symm.empty((size,), dtype=torch.uint8, device=device)
        else:
            local = symm._SymmetricMemory.empty_strided_p2p(
                (size,), (1,), torch.uint8, device
            )

    def rendezvous():
        nonlocal handle
        import torch.distributed._symmetric_memory as symm

        if callable(getattr(symm, "rendezvous", None)):
            handle = symm.rendezvous(local, group)
        else:
            handle = symm._SymmetricMemory.rendezvous(local, group.group_name)
        if not int(handle.multicast_ptr or 0):
            raise RuntimeError("symmetric memory has no NVSwitch multicast pointer")
        return int(getattr(handle, "offset", 0))

    try:
        _collect(group, allocate)
        offsets = _collect(group, rendezvous)
        if len(set(offsets)) != 1:
            # The public allocator may suballocate. A multicast address uses
            # one byte offset for all replicas, even when local VAs differ.
            handle = local = None
            _collect(group, lambda: allocate(dedicated=True))
            if len(set(_collect(group, rendezvous))) != 1:
                raise NvlinkUnavailable("unequal symmetric allocation offsets across ranks")
    except NvlinkUnavailable as exc:
        logging.getLogger(__name__).warning(
            "NVLS multicast unavailable (%s); using unicast MoE NVLink collectives", exc
        )
        return None, None
    return local, handle


class MoeNvlinkIpcWorkspace:
    """Eight peer-mapped GPUs, one ordered sequence of MoE graph launches.

    Construct and close collectively outside capture. All ranks submit the same
    operations and bucket sizes, and keep the pool until the final replay retires.
    Native multicast_bytes includes both halves and the per-CTA semaphores.
    The native constructor initializes them before any peer can publish.
    """

    def __init__(self, group, device, max_tokens, hidden, *, use_multicast=True):
        import socket

        import torch.distributed as dist

        from batchgen_kernels.common.peer_storage import (
            _check_peers,
            _collect,
            map_peer_storage,
        )

        if (
            torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError("prepare MoE IPC before CUDA graph capture")
        self.group = group
        self.rank = dist.get_rank(group)
        self._native = None
        self._multicast_handle = None
        self.capacity = max_tokens

        def identify():
            if dist.get_world_size(group) != 8:
                raise ValueError("MoE NVLink requires an eight-rank TP group")
            self.device = _check_blackwell(device)
            index = torch.cuda.current_device()
            if self.device.index not in (None, index):
                raise RuntimeError(
                    "prepare MoE IPC on the current device before CUDA graph capture"
                )
            self.device = torch.device("cuda", index)
            ext = load_extension(
                "batchgen_kernels.moe._C_mxfp4_decode_sm100",
                allow_dev_jit=False,
            )
            self._type = ext.MoeNvlinkIpcWorkspace
            unicast_bytes = self._type.storage_bytes(max_tokens, hidden)
            multicast_bytes = self._type.multicast_bytes(max_tokens, hidden) if use_multicast else 0
            return (
                socket.gethostname(),
                str(torch.cuda.get_device_properties(index).uuid),
                (
                    max_tokens,
                    hidden,
                    use_multicast,
                    unicast_bytes,
                    multicast_bytes,
                ),
            )

        peers = _collect(group, identify)
        timeout = (
            dist.constants.default_pg_nccl_timeout
            if dist.get_backend(group) == "nccl"
            else dist.constants.default_pg_timeout
        )
        timeout_ns = int(timeout.total_seconds() * 1_000_000_000)

        def validate_topology():
            visible = {
                str(torch.cuda.get_device_properties(i).uuid): i
                for i in range(torch.cuda.device_count())
            }
            _check_peers(peers, visible, self.rank, self.device.index)

        _collect(group, validate_topology)
        unicast_bytes, multicast_bytes = peers[self.rank][2][-2:]
        if use_multicast:
            self._local, self._multicast_handle = _multicast_storage(
                group, self.device, multicast_bytes
            )
            if self.has_nvls_multicast:
                def initialize():
                    local_buf = self._local
                    local_ptr = int(local_buf.data_ptr())
                    rank = self.rank
                    peer_ptrs = [
                        int(self._multicast_handle.get_buffer(
                            r, (multicast_bytes,), torch.uint8
                        ).data_ptr())
                        for r in range(8)
                    ]
                    if len(peer_ptrs) != 8 or peer_ptrs[rank] != local_ptr:
                        raise ValueError(
                            "NVLS peer mappings do not match local symmetric storage"
                        )
                    self._native = self._type(
                        self._local, int(self._multicast_handle.multicast_ptr),
                        self.rank, max_tokens, hidden, timeout_ns, peer_ptrs,
                    )
                    torch.cuda.synchronize(self.device)

                _collect(group, initialize)
                return

        def reserve():
            return torch.zeros(
                unicast_bytes, device=self.device, dtype=torch.uint8
            )

        self._local, self._native = map_peer_storage(
            group,
            self.device,
            reserve,
            lambda buffers: self._type(
                buffers, self.rank, max_tokens, hidden, timeout_ns
            ),
        )

    @property
    def has_nvls_multicast(self) -> bool:
        return self._multicast_handle is not None

    @property
    def native(self):
        if self._native is None:
            raise RuntimeError("MoE IPC workspace is closed")
        return self._native

    def front_mxfp8_quant_allgather(
        self, latent_columns, num_valid_tokens, q, sf
    ):
        self.native.front_mxfp8_quant_allgather(
            latent_columns, num_valid_tokens, q, sf
        )

    def moe_finalize_ar_rmsnorm(
        self, projected, scores, weight, eps, out, trigger_after_push=False
    ):
        """Finalize [B, 16, hidden] to [B, hidden/8] or full [B, hidden]."""
        self.native.moe_finalize_ar_rmsnorm(
            projected, scores, weight, eps, out, trigger_after_push
        )
        return out

    def up_pull_buffer(self, slot, rows, cols):
        """Return a contiguous BF16 producer view of one local symmetric slot.

        Rows must be 1..capacity; columns must be 8..1024 and divisible by eight.
        Keep this workspace open while the view or captured graph is in use.
        Alternate slots 0 and 1 on consecutive calls on all eight ranks.
        """
        return self.native.up_pull_buffer(slot, rows, cols)

    def allgather_add_pull_bf16(self, slot, addend, out, cols):
        """Pull each peer's producer view and add contiguous BF16 rows in FP32.

        Requires NVLS peer mappings and 16-byte aligned [rows, 8*cols] tensors.
        Output may equal addend, but neither may overlap symmetric storage.
        Enqueue the producer and pull on the same stream, alternating slots.
        """
        self.native.allgather_add_pull_bf16(slot, addend, out, cols)
        return out

    def allgather_add_bf16(
        self, local_slice, addend, out, wait_shared_done: bool = False
    ):
        """Gather BF16 output columns and add replicated BF16 rows in FP32.

        Accepts B=0..capacity and H_local divisible by eight, at most 1024.
        All tensors are contiguous and 16-byte aligned. The output may equal
        addend; partial overlap and overlap with local_slice are rejected.
        """
        self.native.allgather_add_bf16(local_slice, addend, out, wait_shared_done)
        return out

    def up_proj_allgather_add_bf16(self, x, weight, addend, out):
        """Project BF16 rows, gather columns over NVLS, and add BF16 rows.

        Requires contiguous BF16 x[B, K], weight[N_local, K] and
        addend/out[B, 8*N_local], all 16-byte aligned. B is 1..32 within
        capacity, K is positive and divisible by 64, and N_local is 8..1024
        divisible by eight. Output may equal addend, but may not partially
        overlap it or overlap x or weight. Unsupported inputs raise.
        """
        self.native.up_proj_allgather_add_bf16(x, weight, addend, out)
        return out

    def up_proj_gemv_push_bf16(self, x, weight):
        """Prefetch projection weights and push local BF16 columns over NVLS.

        Requires NVLS, 1 <= B <= min(capacity, 8), K == 3584 and positive
        N_local <= 1024 divisible by eight. Input and weight are contiguous,
        32-byte aligned BF16. Must be paired with allgather_add_bf16_recv on
        the same stream before any other gather collective.
        """
        self.native.up_proj_gemv_push_bf16(x, weight)

    def allgather_add_bf16_recv(self, addend, out, cols):
        """Receive pushed BF16 columns over NVLS and add replicated BF16 rows.

        Requires NVLS, 1 <= B <= min(capacity, 8), positive cols <= 1024
        divisible by eight, and contiguous 16-byte aligned BF16
        addend/out[B, 8*cols]. Output may equal addend, but partial overlap
        is rejected. Retires the gather phase started by up_proj_gemv_push_bf16.
        """
        self.native.allgather_add_bf16_recv(addend, out, cols)
        return out

    def up_proj_gemv_allgather_add_bf16(self, x, weight, addend, out):
        """Prefetch projection weights, then gather and add the BF16 result.

        Requires NVLS, 1 <= B <= min(capacity, 8), K == 3584 and positive
        N_local <= 1024 divisible by eight. Input and weight are contiguous,
        32-byte aligned BF16; addend/out[B, 8*N_local] are contiguous,
        16-byte aligned BF16. Output may equal addend, but other output
        overlap is rejected. The resident weight must be ready before the
        preceding PDL producer triggers; x/addend follow stream ordering.
        """
        self.native.up_proj_gemv_allgather_add_bf16(x, weight, addend, out)
        return out

    def ar_attn_res_rmsnorm(
        self, partial, prefix, block_residual, cw, norm_weight,
        res_eps, norm_eps, norm_out, prefix_out=None, write_prefix_out=True,
    ):
        """Reduce, merge the BF16 prefix, depth-mix and normalize in one launch.

        Bank rows and prefix output may have padded row strides. The score
        weight is FP32. Returns (norm_out, prefix_out); the latter is None
        when write_prefix_out is false. All ranks use the same call order.
        """
        if write_prefix_out and prefix_out is None:
            prefix_out = torch.empty_like(norm_out)
        self.native.ar_attn_res_rmsnorm(
            partial, prefix, block_residual, cw, norm_weight,
            res_eps, norm_eps, norm_out, prefix_out, write_prefix_out,
        )
        return norm_out, prefix_out if write_prefix_out else None

    def allgather_add_attn_res_rmsnorm(
        self, local_slice, addend, prefix, block_residual, cw, norm_weight,
        res_eps, norm_eps, norm_out, prefix_out=None, write_prefix_out=True,
    ):
        """Gather columns and fuse the two BF16 adds, depth mix and RMSNorm."""
        if write_prefix_out and prefix_out is None:
            prefix_out = torch.empty_like(norm_out)
        self.native.allgather_add_attn_res_rmsnorm(
            local_slice, addend, prefix, block_residual, cw, norm_weight,
            res_eps, norm_eps, norm_out, prefix_out, write_prefix_out,
        )
        return norm_out, prefix_out if write_prefix_out else None

    def all_reduce_bf16(
        self, x: torch.Tensor, out: torch.Tensor | None = None, max_ctas: int = 0,
        signal_shared_done: bool = False,
    ) -> torch.Tensor:
        """Sum BF16 rows across eight ranks; zero uses the path's default CTA cap.

        All ranks must use the same max_ctas for each collective call.
        """
        if max_ctas < 0:
            raise ValueError("max_ctas must be nonnegative")
        if out is None:
            out = torch.empty_like(x)
        self.native.nvls_allreduce_bf16(x, out, max_ctas, signal_shared_done)
        return out

    def close(self):
        import torch.distributed as dist

        if self._native is not None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("close MoE IPC after CUDA graph retirement")
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            self._native = None
            dist.barrier(group=self.group)
            self._multicast_handle = None
            self._local = None

    def __del__(self):
        # GC is local and may follow an exception. Finish local reads before
        # dropping imported mappings. Torch IPC refs retain exporters.
        if getattr(self, "_native", None) is not None and getattr(self, "device", None) is not None:
            torch.cuda.synchronize(self.device)
