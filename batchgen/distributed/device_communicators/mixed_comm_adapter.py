"""FlashInfer mixed_comm transport for single-node 8-rank decode collectives.

Replaces NCCL and vLLM CustomAllreduce across all three decode collective
classes on NVSwitch/NVLink-multicast Blackwell/Hopper nodes:
  - BF16 TP activation all-reduce (attention o_proj + MoE up/shared_experts)
  - FP32 MoE combine all-reduce (rank-major sharded latent combine)
  - FP32 packed MoE dispatch all-gather (x_latent bf16 + topk_idx int32 + topk_weight fp32)

Mixed-comm VMM handlers release physical backing on prefill entry and restore
the same graph-captured addresses on decode entry. The optional fused GEMM
workspace follows this lifecycle when its backend supports checkpointing.
"""

from __future__ import annotations

import contextlib
import logging
import math
from ctypes import c_void_p
from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

# Access granularity required by mixed_comm's 16-byte vectorized loads/stores.
MIXED_COMM_ACCESS_BYTES = 16

# Per-rank payload threshold (bytes) switching ALLREDUCE from one-shot
# multicast (OPT_WAITS_MC) to reduce-scatter + all-gather (OPT_BYTES1_UC).
DEFAULT_AR_BYTES1_THRESHOLD = 512 * 1024  # 512 KiB

# Limit dispatch AllGather to leave SMs available for the router and shared experts.
DEFAULT_DP_ALLGATHER_GRID_SIZE = 64

# Conservative single-node 8-rank VMM upper bound with all 3 handlers at full
# SM grid size: tp_bf16 (165,675,008 B) + tp_fp32 (165,675,008 B) +
# dp_fp32 (98,566,144 B) = 429,916,160 B. Released to 0 B during prefill via
# checkpoint_prepare().
MIXED_COMM_TP8_3HANDLER_VMM_BYTES = 165_675_008 * 2 + 98_566_144


def select_gemm_allreduce_eligible(
    m: int, n: int, k: int, *, dtype: torch.dtype, is_contiguous_2d: bool,
    max_tokens: int = 128, max_hidden: int = 7168,
) -> bool:
    return (
        dtype == torch.bfloat16 and is_contiguous_2d
        and 0 < m <= max_tokens and 0 < n <= max_hidden and n % 64 == 0
        and k > 0 and k % 128 == 0
    )


def gemm_allreduce_inputs_eligible(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.ndim == weight.ndim == 2 and x.shape[1] == weight.shape[1]
        and x.device == weight.device and x.dtype == weight.dtype
        and select_gemm_allreduce_eligible(
            x.shape[0], weight.shape[0], x.shape[1], dtype=x.dtype,
            is_contiguous_2d=x.is_contiguous() and weight.is_contiguous(),
        )
    )


def _cake_workspace_bytes(ws) -> int:
    # Count the rank-local VMM allocation (including alignment and signal pad),
    # the two device pointer tables, and the protocol flags. Peer mappings alias
    # the other ranks' allocations.
    memory = getattr(getattr(ws, "handle", None), "mcast_device_memory", None)
    if memory is not None and hasattr(memory, "get_allocation_size"):
        tables = len(memory.get_buffer_ptrs_host()) + len(memory.get_signal_pad_ptrs_host())
        return memory.get_allocation_size() + 8 * tables + ws.buffer_flags.nbytes
    if hasattr(ws, "workspace_size_bytes"):
        return int(ws.workspace_size_bytes) + getattr(getattr(ws, "buffer_flags", None), "nbytes", 0)
    raise ValueError("MNNVL workspace does not expose its allocated size")


def select_allreduce_mode(
    nbytes: int,
    mixed_comm_mode_enum,
    *,
    bytes1_threshold: int = DEFAULT_AR_BYTES1_THRESHOLD,
):
    """Deterministic mode choice shared across all ranks (zero rank divergence)."""
    if nbytes >= bytes1_threshold:
        return mixed_comm_mode_enum.FUSED_OPT_BYTES1_UC
    return mixed_comm_mode_enum.FUSED_OPT_WAITS_MC


def select_allgather_mode(nbytes: int, mixed_comm_mode_enum):
    """Deterministic ALLGATHER mode shared across all ranks."""
    del nbytes
    return mixed_comm_mode_enum.FUSED_OPT_WAITS_MC


class MixedCommDecodeAdapter:
    """Own single-node 8-rank FlashInfer mixed_comm VMM handlers for decode."""

    def __init__(
        self,
        group,
        device: torch.device,
        *,
        ar_bytes1_threshold: int = DEFAULT_AR_BYTES1_THRESHOLD,
        grid_size: Optional[int] = None,
        dp_grid_size: Optional[int] = DEFAULT_DP_ALLGATHER_GRID_SIZE,
        enable_cake_gemm: bool = False,
        enable_rmsnorm_fusion: bool = False,
        nvls_workspace=None,
        use_nvls_ar_max_bytes: int = 0,
    ) -> None:
        ranks = dist.get_process_group_ranks(group)
        if len(ranks) != 8:
            raise RuntimeError(
                "--decode-comm-backend=mixed_comm requires a single-node "
                f"8-rank group, got {len(ranks)} ranks"
            )
        world_rank = int(dist.get_rank())
        world_size = int(dist.get_world_size())
        if world_size != 8:
            raise RuntimeError(
                "--decode-comm-backend=mixed_comm requires single-node "
                f"world_size=8, got world_size={world_size}"
            )
        dev = torch.device(device)
        if dev.type != "cuda":
            raise RuntimeError(
                f"MixedCommDecodeAdapter requires a CUDA device, got {dev}"
            )

        try:
            from flashinfer.comm import mixed_comm as fi_mc
        except Exception as exc:
            raise RuntimeError(
                f"Failed to import flashinfer.comm.mixed_comm: {exc}"
            ) from exc

        self._fi = fi_mc
        self._group = group
        self._device = dev
        # The caller owns the workspace and keeps it alive through graph retirement.
        if nvls_workspace is not None and (
            not nvls_workspace.has_nvls_multicast or nvls_workspace.group is not group
            or nvls_workspace.device != dev
        ):
            raise ValueError("NVLS AllReduce requires a multicast workspace on the same group and device")
        if use_nvls_ar_max_bytes < 0:
            raise ValueError("use_nvls_ar_max_bytes must be nonnegative")
        self._nvls_workspace = nvls_workspace
        self._use_nvls_ar_max_bytes = use_nvls_ar_max_bytes
        self._ar_bytes1_threshold = int(ar_bytes1_threshold)
        self._mapped: Optional[bool] = True
        self._closed = False

        def _make_handler(topology: str, dtype: torch.dtype, grid_size: Optional[int]):
            tp = world_size if topology == "tp" else 1
            dp = 1 if topology == "tp" else world_size
            return fi_mc.MixedCommHandler(
                world_rank=world_rank,
                world_size=world_size,
                local_rank=world_rank,
                local_size=world_size,
                inter_rank=0,
                inter_size=1,
                local_tp_size=tp,
                local_dp_size=dp,
                inter_tp_size=1,
                inter_dp_size=1,
                dtype=dtype,
                device=dev,
                grid_size=grid_size,
                use_autotune=False,
            )

        try:
            self._tp_bf16 = _make_handler("tp", torch.bfloat16, grid_size=grid_size)
            self._tp_fp32 = _make_handler("tp", torch.float32, grid_size=grid_size)
            self._dp_fp32 = _make_handler(
                "dp", torch.float32, grid_size=dp_grid_size if grid_size is None else grid_size
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize FlashInfer MixedCommHandler on {dev}: {exc}"
            ) from exc

        self._handlers: Tuple[Tuple[str, object], ...] = (
            ("tp_bf16", self._tp_bf16),
            ("tp_fp32", self._tp_fp32),
            ("dp_fp32", self._dp_fp32),
        )
        self.handler_bytes: Dict[str, int] = {
            name: int(handler.vm_workspace_bytes)
            for name, handler in self._handlers
        }
        self._cake_ws = None
        self._cake_gemm = None
        self.handler_bytes["cake_gemm_ar"] = (
            self._init_cake(world_rank, world_size) if enable_cake_gemm else 0
        )
        self._fusion_ws = None
        if enable_rmsnorm_fusion:
            try:
                self.handler_bytes["rmsnorm_fusion"] = self._init_rmsnorm_fusion(world_rank, world_size)
            except Exception:
                self.close()
                raise
        self.device_bytes: int = sum(self.handler_bytes.values())
        logger.info(
            "[MIXED_COMM] decode transport active on %s (world=%d, "
            "workspace=%.2f MiB: %s, ar_bytes1_threshold=%d B)",
            str(dev),
            world_size,
            self.device_bytes / (1024 ** 2),
            ", ".join(
                f"{k}={v / (1024 ** 2):.2f}MiB"
                for k, v in self.handler_bytes.items()
            ),
            self._ar_bytes1_threshold,
        )

    def _cake_setup_failed(self, error, world_size: int) -> bool:
        errors = [None] * world_size
        dist.all_gather_object(
            errors, str(error) if error is not None else None, group=self._group,
        )
        for rank, reason in enumerate(errors):
            if reason is not None:
                logger.warning("cake_gemm_allreduce unavailable on group rank %d: %s", rank, reason)
                return True
        return False

    def _init_cake(self, rank: int, world_size: int) -> int:
        group = self._tp_bf16.local_comm_group
        error = None
        try:
            from flashinfer.comm import (
                cake_gemm_allreduce,
                create_allreduce_fusion_workspace,
            )

            capability = torch.cuda.get_device_capability(self._device)
            if capability not in ((10, 0), (10, 3)):
                raise ValueError(f"unsupported compute capability {capability}")
        except Exception as exc:
            error = exc
        if self._cake_setup_failed(error, world_size):
            return 0

        workspace = None
        try:
            workspace = create_allreduce_fusion_workspace(
                backend="mnnvl", world_size=world_size, rank=rank,
                gpus_per_node=world_size, max_token_num=128, hidden_dim=7168,
                dtype=torch.bfloat16,
                comm_backend=self._fi.TorchDistBackend(group),
            )
            size = _cake_workspace_bytes(workspace)
        except Exception as exc:
            error = exc
        if self._cake_setup_failed(error, world_size):
            if workspace is not None:
                workspace.destroy()
            return 0
        self._cake_ws = workspace
        self._cake_gemm = cake_gemm_allreduce
        return size

    def _init_rmsnorm_fusion(self, rank: int, world_size: int) -> int:
        # Version-specific ownership: the 0.7.3 workspace wraps
        # trtllm_create_ipc_workspace_for_all_reduce_fusion. Its destroy()
        # alone leaves the low-level IPC registration and control allocation.
        from flashinfer import __version__, comm
        from flashinfer.comm.cuda_ipc import cudart
        from flashinfer.utils import is_confidential_compute

        if __version__.split("+")[0] != "0.7.3":
            raise RuntimeError("Decode RMSNorm fusion requires FlashInfer 0.7.3")
        if is_confidential_compute():
            raise RuntimeError("Decode RMSNorm fusion requires checkpointable symmetric device memory")
        self._ar_fusion = comm.trtllm_allreduce_fusion
        self._finalize_fusion = comm.trtllm_moe_finalize_allreduce_fusion
        self._ar_pattern = comm.AllReduceFusionPattern.kARResidualRMSNorm
        self._release_fusion_ipc = comm.trtllm_destroy_ipc_workspace_for_all_reduce_fusion
        self._free_control = cudart.cudaFree
        group = self._tp_bf16.local_comm_group
        self._fusion_ws = ws = comm.create_allreduce_fusion_workspace(
            backend="trtllm", rank=rank, world_size=world_size, max_token_num=512,
            hidden_dim=7168, dtype=torch.bfloat16, group=group,
            comm_backend=self._fi.TorchDistBackend(group),
        )
        # Three rank-local VMM allocations and their unicast device pointer
        # tables, the combined device pointer table, and five int32 flags.
        return ws.workspace_tensor.nbytes + 5 * 4 + sum(
            handle.get_allocation_size() + 8 * len(handle.get_buffer_ptrs_host())
            for handle in ws.mem_handles
        )

    def _check_fusion_tensor(self, name, tensor, shape, dtype=torch.bfloat16):
        if (tensor.shape != shape or tensor.device != self._device
                or tensor.dtype != dtype or not tensor.is_contiguous()):
            raise ValueError(f"Expected contiguous {name} {tuple(shape)} with {dtype} on {self._device}")
        if dtype == torch.bfloat16 and tensor.data_ptr() % MIXED_COMM_ACCESS_BYTES:
            raise ValueError(f"Expected 16-byte aligned {name}")

    def _check_rmsnorm_buffers(self, residual, weight, eps, norm_out, residual_out):
        if self._fusion_ws is None or not self._mapped:
            raise RuntimeError("Decode RMSNorm fusion workspace is unavailable")
        if (residual.ndim != 2 or not 0 < residual.size(0) <= 512
                or residual.size(1) not in (3584, 7168)):
            raise ValueError("Decode RMSNorm fusion requires 1..512 rows of width 3584 or 7168")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("RMSNorm epsilon must be finite and positive")
        self._check_fusion_tensor("residual", residual, residual.shape)
        self._check_fusion_tensor("weight", weight, (residual.size(1),))
        self._check_fusion_tensor("norm_out", norm_out, residual.shape)
        self._check_fusion_tensor("residual_out", residual_out, residual.shape)
        if abs(norm_out.data_ptr() - residual_out.data_ptr()) < norm_out.nbytes:
            raise ValueError("norm_out and residual_out must have disjoint storage")

    def all_reduce_rmsnorm(
        self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, *,
        use_oneshot: bool, norm_out: torch.Tensor, residual_out: torch.Tensor,
    ) -> torch.Tensor:
        """Write the reduced sum plus residual and its weighted RMSNorm."""
        self._check_rmsnorm_buffers(residual, weight, eps, norm_out, residual_out)
        self._check_fusion_tensor("input", x, residual.shape)
        ws = self._fusion_ws
        if not isinstance(use_oneshot, bool):
            raise ValueError("use_oneshot must explicitly select one-shot or two-shot")
        if not use_oneshot and x.size(0) <= ws.world_size:
            raise ValueError("Two-shot all-reduce requires more rows than ranks")
        self._ar_fusion(
            allreduce_in=x, world_size=ws.world_size, world_rank=ws.rank,
            token_num=x.size(0), hidden_dim=x.size(1), workspace_ptrs=ws.workspace_tensor,
            launch_with_pdl=True, trigger_completion_at_end=True, fp32_acc=True,
            pattern_code=self._ar_pattern, use_oneshot=use_oneshot,
            residual_in=residual, rms_gamma=weight, rms_eps=eps, residual_out=residual_out,
            norm_out=norm_out, allreduce_out=None, quant_out=None, scale_out=None,
            scale_factor=None, layout_code=None, metadata=ws.metadata,
        )
        return norm_out

    def moe_finalize_all_reduce_rmsnorm(
        self, experts: torch.Tensor, indices: torch.Tensor, scales: torch.Tensor,
        residual: torch.Tensor, weight: torch.Tensor, eps: float, *,
        norm_out: torch.Tensor, residual_out: torch.Tensor,
    ) -> torch.Tensor:
        """Finalize 16 BF16 expert contributions per row, then reduce, add and normalize.

        indices maps each token/route to a row of experts (-1 for a missing route).
        The TRT-LLM kernel reads scales in the activation dtype.
        """
        self._check_rmsnorm_buffers(residual, weight, eps, norm_out, residual_out)
        if experts.ndim != 2 or experts.size(0) == 0:
            raise ValueError("Expected a nonempty matrix of expert rows")
        self._check_fusion_tensor("experts", experts, (experts.size(0), residual.size(1)))
        routes = (residual.size(0), 16)
        self._check_fusion_tensor("indices", indices, routes, torch.int32)
        self._check_fusion_tensor("scales", scales, routes)
        ws = self._fusion_ws
        self._finalize_fusion(
            allreduce_in=experts, residual_in=residual, norm_weight=weight,
            expanded_idx_to_permuted_idx=indices, norm_out=norm_out, residual_out=residual_out,
            quant_out=None, scale_out=None, workspace_ptrs=ws.workspace_tensor,
            launch_with_pdl=True, world_rank=ws.rank, world_size=ws.world_size, eps=eps,
            shared_expert_output=None, expert_scale_factor=scales, routed_scaling_factor=None,
            backend="trtllm",
        )
        return norm_out

    @property
    def supports_gemm_all_reduce(self) -> bool:
        return self.mapped and self._cake_ws is not None

    def gemm_all_reduce(
        self, x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.supports_gemm_all_reduce:
            raise RuntimeError("Decode GEMM all-reduce workspace is unavailable")
        if x.device != self._device or not gemm_allreduce_inputs_eligible(x, weight):
            raise ValueError("Ineligible decode GEMM all-reduce inputs")
        shape = (x.shape[0], weight.shape[0])
        if out is None:
            out = x.new_empty(shape)
        elif (out.shape != shape or out.device != x.device or out.dtype != x.dtype
              or not out.is_contiguous()):
            raise ValueError("Ineligible decode GEMM all-reduce output")
        return self._cake_gemm(x, weight, out, self._cake_ws, launch_with_pdl=True)

    @property
    def mapped(self) -> bool:
        return self._mapped is True

    def should_use(self, tensor: torch.Tensor) -> bool:
        if not isinstance(tensor, torch.Tensor):
            return False
        if tensor.device != self._device:
            return False
        if tensor.dtype not in (torch.bfloat16, torch.float32):
            return False
        if tensor.ndim < 2 or not tensor.is_contiguous():
            return False
        nbytes = tensor.numel() * tensor.element_size()
        return nbytes > 0 and (nbytes % MIXED_COMM_ACCESS_BYTES == 0)

    def all_reduce(
        self,
        tensor: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self._mapped:
            raise RuntimeError(
                "MixedCommDecodeAdapter.all_reduce called while VMM backing is "
                "unmapped for prefill; restore_for_decode() must run first"
            )
        if not self.should_use(tensor):
            raise RuntimeError(
                "MixedCommDecodeAdapter.all_reduce received ineligible tensor: "
                f"shape={tuple(tensor.shape)} dtype={tensor.dtype} "
                f"device={tensor.device} contiguous={tensor.is_contiguous()}"
            )
        nbytes = tensor.numel() * tensor.element_size()
        if (self._nvls_workspace is not None and tensor.dtype == torch.bfloat16
                and tensor.ndim in (2, 3) and tensor.size(-1) == 7168
                and nbytes <= self._use_nvls_ar_max_bytes
                and tensor.numel() <= self._nvls_workspace.capacity * 7168):
            return self._nvls_workspace.all_reduce_bf16(tensor, out)
        handler = (
            self._tp_fp32 if tensor.dtype == torch.float32 else self._tp_bf16
        )
        mode = select_allreduce_mode(
            nbytes,
            self._fi.MixedCommMode,
            bytes1_threshold=self._ar_bytes1_threshold,
        )
        return self._fi.run_mixed_comm(
            self._fi.MixedCommOp.ALLREDUCE,
            handler,
            tensor,
            out,
            mode=mode,
        )

    def all_gather_fp32(
        self,
        x_in: torch.Tensor,
        x_out: torch.Tensor,
    ) -> torch.Tensor:
        if not self._mapped:
            raise RuntimeError(
                "MixedCommDecodeAdapter.all_gather_fp32 called while VMM "
                "backing is unmapped for prefill; restore_for_decode() must run first"
            )
        if (
            x_in.dtype != torch.float32
            or x_out.dtype != torch.float32
            or x_in.ndim < 2
            or x_out.ndim != x_in.ndim
            or not x_in.is_contiguous()
            or not x_out.is_contiguous()
            or (x_in.numel() * 4) % MIXED_COMM_ACCESS_BYTES != 0
        ):
            raise RuntimeError(
                "MixedCommDecodeAdapter.all_gather_fp32 received invalid "
                f"tensors: in={tuple(x_in.shape)}/{x_in.dtype} "
                f"out={tuple(x_out.shape)}/{x_out.dtype}"
            )
        nbytes = x_in.numel() * 4
        mode = select_allgather_mode(nbytes, self._fi.MixedCommMode)
        return self._fi.run_mixed_comm(
            self._fi.MixedCommOp.ALLGATHER,
            self._dp_fp32,
            x_in,
            x_out,
            mode=mode,
        )

    def capture(self):
        """MixedComm uses fixed VMM virtual addresses; no IPC capture swap needed."""
        return contextlib.nullcontext()

    def release_for_prefill(self) -> None:
        """Unmap physical VMM pages while preserving graph-captured VAs."""
        if self._closed or self._mapped is False:
            return
        # A partial checkpoint must block collectives. The workspace methods
        # are idempotent, so either phase can retry from this state.
        self._mapped = None
        for _, handler in self._handlers:
            handler.checkpoint_prepare()
        if self._cake_ws is not None and hasattr(self._cake_ws, "checkpoint_prepare"):
            self._cake_ws.checkpoint_prepare()
        if self._fusion_ws is not None:
            self._fusion_ws.checkpoint_prepare()
        self._mapped = False
        logger.info("[MIXED_COMM] released decode VMM backing for prefill")

    def restore_for_decode(self) -> None:
        """Remap physical VMM pages at retained graph-captured VAs."""
        if self._closed or self._mapped is True:
            return
        self._mapped = None
        for _, handler in self._handlers:
            backend = self._fi.TorchDistBackend(handler.local_comm_group)
            handler.checkpoint_restore(backend)
        if self._cake_ws is not None and hasattr(self._cake_ws, "checkpoint_restore"):
            backend = self._fi.TorchDistBackend(self._tp_bf16.local_comm_group)
            self._cake_ws.checkpoint_restore(backend)
        if self._fusion_ws is not None:
            backend = self._fi.TorchDistBackend(self._tp_bf16.local_comm_group)
            self._fusion_ws.checkpoint_restore(backend)
        self._mapped = True
        logger.info("[MIXED_COMM] restored decode VMM backing for decode")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._nvls_workspace = None
        self._mapped = False
        if self._fusion_ws is not None:
            ws = self._fusion_ws
            self._release_fusion_ipc(ws.ipc_handles)
            self._free_control(c_void_p(ws.metadata["control_flag_ptr"]))
            ws.destroy()
            self._fusion_ws = None
        if self._cake_ws is not None:
            self._cake_ws.destroy()
            self._cake_ws = None
        for _, handler in self._handlers:
            handler.shutdown()
