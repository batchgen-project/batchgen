"""Graph-capturable eight-rank AllReduce, block attention residual and RMSNorm."""

from __future__ import annotations

import socket

import torch
import torch.distributed as dist

from batchgen_kernels import load_extension as _load_extension

# Registration in batchgen_kernels/setup.py (paths relative to that setup script):
# CUDAExtension(
#     name="batchgen_kernels.attention._C_attn_res_allreduce_nvlink",
#     sources=["src/attention/attn_res_allreduce_nvlink.cu"],
#     extra_compile_args={
#         "cxx": ["-O3"],
#         "nvcc": ["-O3", _CXX_STD, "--expt-relaxed-constexpr",
#                  "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
#                  "--threads", _nvcc_threads] + _sm80_gencode,
#     },
# ),

_EXTENSION = "batchgen_kernels.attention._C_attn_res_allreduce_nvlink"


def load_extension():
    try:
        return _load_extension(_EXTENSION, allow_dev_jit=False)
    except ImportError as exc:
        raise RuntimeError(f"Build {_EXTENSION} before creating its IPC workspace") from exc


def _check_capacity(world, max_tokens, hidden):
    if world != 8:
        raise ValueError("IPC AllReduce requires world_size=8")
    if not isinstance(hidden, int) or not (512 <= hidden <= 8192 and hidden % 512 == 0):
        raise ValueError("hidden must be a multiple of 512 in [512, 8192]")
    if not isinstance(max_tokens, int) or not 1 <= max_tokens < 2**31:
        raise ValueError("max_tokens must be a positive int32")


class AttnResAllReduceWorkspace:
    """Collectively create and close on eight distinct peer-accessible local GPUs.

    Submit matching shapes in identical order on all ranks. Serialize producers,
    calls and graph replays through stream order or explicit stream dependencies.
    Keep the workspace and tensor addresses alive until the last replay finishes.
    """

    def __init__(self, max_tokens: int, hidden: int = 7168, *, group=None, device=None):
        if not dist.is_initialized():
            raise RuntimeError("initialize a distributed process group before IPC setup")
        world = dist.get_world_size(group)
        if world != 8:
            raise ValueError("IPC AllReduce requires world_size=8")
        self.group = group
        self.max_tokens = max_tokens
        self.hidden = hidden
        self._native = None
        local = None
        try:
            _check_capacity(world, max_tokens, hidden)
            device = torch.device("cuda" if device is None else device)
            if device.type != "cuda" or not torch.cuda.is_available():
                raise ValueError("IPC workspace requires a CUDA device")
            index = torch.cuda.current_device() if device.index is None else device.index
            self.device = torch.device("cuda", index)
            with torch.cuda.device(self.device):
                local = load_extension().Workspace(index, dist.get_rank(group), max_tokens, hidden)
                identity = str(torch.cuda.get_device_properties(index).uuid)
                record = (None, socket.gethostname(), identity, max_tokens, hidden, local.handle())
        except Exception as exc:
            record = (str(exc),)

        records = [None] * world
        dist.all_gather_object(records, record, group=group)
        errors = [r[0] for r in records if r[0] is not None]
        if errors:
            raise RuntimeError(f"IPC allocation failed: {errors}")
        if len({(r[1], r[3], r[4]) for r in records}) != 1 or len({r[2] for r in records}) != 8:
            raise ValueError("IPC requires one node, eight distinct devices and matching capacities")
        try:
            local.connect([r[5] for r in records])
            error = None
        except RuntimeError as exc:
            error = str(exc)
        errors = [None] * world
        dist.all_gather_object(errors, error, group=group)
        if any(e is not None for e in errors):
            local.disconnect()
            dist.barrier(group=group)
            raise RuntimeError(f"IPC peer mapping failed: {errors}")
        self._native = local
        self._slots = local.input_slots()

    def input_buffer(self, slot: int, tokens: int) -> torch.Tensor:
        """View for an upstream producer. The first call uses slot 0, then alternates.

        A captured pointer may name either slot. When replay selects the other
        slot the kernel stages this view just like any external input.
        """
        if self._native is None:
            raise RuntimeError("IPC workspace is closed")
        if slot not in (0, 1) or not 1 <= tokens <= self.max_tokens:
            raise ValueError("invalid IPC slot or token count")
        return self._slots[slot, :tokens]

    def close(self):
        """Collective teardown after final use, including all captured replays."""
        if self._native is not None:
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            self._native.disconnect()
            dist.barrier(group=self.group)  # All importers have released the exporters.
            self._native = None
            self._slots = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _validate_inputs(ws, partial, prefix_sum, bank, cw, weight, norm_out, prefix_out,
                     write_prefix_out):
    if not isinstance(partial, torch.Tensor) or partial.ndim != 2:
        raise ValueError("partial must have shape [B,H]")
    b, h = partial.shape
    if not 1 <= b <= ws.max_tokens or h != ws.hidden:
        raise ValueError("partial exceeds workspace capacity or has the wrong hidden size")
    if not isinstance(bank, torch.Tensor) or bank.ndim != 3 or not 1 <= bank.size(1) <= 8:
        raise ValueError("bank must have shape [B,NB,H] with NB in [1,8]")

    def check(t, name, shape, dtype=torch.bfloat16):
        if not isinstance(t, torch.Tensor) or t.shape != shape or t.dtype != dtype:
            raise ValueError(f"{name} must have shape {shape} and dtype {dtype}")
        if t.device != ws.device or not t.is_contiguous() or t.data_ptr() % 16:
            raise ValueError(f"{name} must be contiguous and 16-byte aligned on {ws.device}")

    check(partial, "partial", (b, h))
    if prefix_sum is not None:
        check(prefix_sum, "prefix_sum", (b, h))
    check(bank, "bank", (b, bank.size(1), h))
    check(cw, "cw", (h,), torch.float32)
    check(weight, "weight", (h,))
    check(norm_out, "norm_out", (b, h))
    if write_prefix_out or prefix_out is not None:
        check(prefix_out, "prefix_out", (b, h))

    def overlaps(a, b):
        return a.data_ptr() < b.data_ptr() + b.nbytes and b.data_ptr() < a.data_ptr() + a.nbytes

    slots = ws._slots
    if overlaps(partial, slots) and partial.data_ptr() not in (
        slots.data_ptr(), slots.data_ptr() + slots.nbytes // 2
    ):
        raise ValueError("partial inside IPC storage must start at an input slot")
    for t in (prefix_sum, bank, cw, weight):
        if t is not None and overlaps(t, slots):
            raise ValueError("only partial may use IPC input storage")
    read_only = (slots, partial, bank, cw, weight)
    if any(overlaps(norm_out, t) for t in read_only) or (
        prefix_sum is not None and overlaps(norm_out, prefix_sum)
    ):
        raise ValueError("norm_out must be disjoint from inputs")
    if write_prefix_out:
        # Each thread reads its own prefix vector before overwriting it.
        if any(overlaps(prefix_out, t) for t in (*read_only, norm_out)) or (
            prefix_sum is not None and overlaps(prefix_out, prefix_sum)
            and prefix_out.data_ptr() != prefix_sum.data_ptr()
        ):
            raise ValueError("prefix_out must be disjoint or exactly alias prefix_sum")


def fused_nvlink_ar_attnres_rmsnorm(
    workspace: AttnResAllReduceWorkspace, partial: torch.Tensor, prefix_sum: torch.Tensor | None,
    bank: torch.Tensor, cw: torch.Tensor, weight: torch.Tensor, *,
    norm_out: torch.Tensor, prefix_out: torch.Tensor | None = None,
    write_prefix_out: bool = True, res_eps: float = 1e-5,
):
    """Write preallocated outputs. Pass prefix_sum=None at a block boundary.

    cw is the combined FP32 score weight. The final RMSNorm uses epsilon 1e-5.
    Returns (norm_out, prefix_out), with None for the disabled prefix output.
    """
    if not isinstance(workspace, AttnResAllReduceWorkspace) or workspace._native is None:
        raise RuntimeError("an initialized IPC workspace is required")
    _validate_inputs(workspace, partial, prefix_sum, bank, cw, weight, norm_out,
                     prefix_out, write_prefix_out)
    target = prefix_out if write_prefix_out else None
    workspace._native.attn_res_allreduce_rmsnorm_nvlink(
        partial, prefix_sum, bank, cw, weight, norm_out, target, res_eps
    )
    return norm_out, target
