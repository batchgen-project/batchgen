"""FlashInfer 0.7.3 routed decode adapters for BatchGen's shuffled MXFP4 store.

Weights must already have the store's tile-128 row permutation and interleaved
block scales. Shape checks cannot distinguish a raw checkpoint from that layout.
The only weight transformations here are storage-sharing dtype and shape views.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)
_FP8 = torch.float8_e4m3fn


def require_flashinfer_073():
    import flashinfer

    if flashinfer.__version__.split("+")[0] != "0.7.3":
        raise RuntimeError(
            f"Expected FlashInfer 0.7.3, found {flashinfer.__version__}"
        )


def _check_tensor(name, tensor, shape, dtypes, device):
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} requires a tensor")
    if tuple(tensor.shape) != shape or tensor.dtype not in dtypes:
        raise ValueError(
            f"{name} requires shape {shape} and dtype {dtypes}, "
            f"got {tuple(tensor.shape)} and {tensor.dtype}"
        )
    if tensor.device != device or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous on {device}")


def _check_device(device):
    if device.type != "cuda" or torch.cuda.get_device_capability(
        device
    ) not in ((10, 0), (10, 3)):
        raise NotImplementedError(
            "Prims-TS requires CUDA compute capability 10.0 or 10.3"
        )


def shuffled_situ_weight_view(g1_w, g1_s, g2_w, g2_s):
    """Bind the store buffers and allocate the constant per-expert ABI scalars."""
    if g1_w.ndim != 3:
        raise ValueError(
            "g1_w must have shape [local experts, 2 * intermediate, hidden / 2]"
        )
    local, rows, packed_hidden = g1_w.shape
    hidden, inter = 2 * packed_hidden, rows // 2
    if min(local, inter, hidden) < 1 or rows % 2 or inter % 128 or hidden % 128:
        raise ValueError(
            "expected positive expert count and hidden/intermediate multiples of 128"
        )
    device = g1_w.device
    for name, tensor, shape in (
        ("g1_w", g1_w, (local, 2 * inter, hidden // 2)),
        ("g1_s", g1_s, (local, rows * (hidden // 32))),
        ("g2_w", g2_w, (local, hidden, inter // 2)),
        ("g2_s", g2_s, (local, hidden * (inter // 32))),
    ):
        _check_tensor(name, tensor, shape, (torch.uint8,), device)

    ones = torch.ones(local, device=device, dtype=torch.float32)
    return dict(
        gemm1_weights=g1_w,
        gemm1_weights_scale=g1_s.view(_FP8).view(local, rows, hidden // 32),
        gemm2_weights=g2_w,
        gemm2_weights_scale=g2_s.view(_FP8).view(local, hidden, inter // 32),
        output1_scale_scalar=ones,
        output1_scale_gate_scalar=ones,
        output2_scale_scalar=ones,
        gemm1_alpha=torch.full_like(ones, 4.0),
        gemm1_beta=torch.full_like(ones, 25.0),
    )


class PrimsTsFp4RoutedRunner:
    """Routed MXFP8 x MXFP4 SiTU, finalized directly into the caller's out."""

    def __init__(
        self,
        g1_w,
        g1_s,
        g2_w,
        g2_s,
        *,
        num_experts,
        top_k,
        expert_start=0,
        weight_layout=0,
        beta=4.0,
        linear_beta=25.0,
        enable_pdl=True,
    ):
        if weight_layout != 0:
            raise ValueError(
                "BatchGen shuffled MXFP4 requires weight_layout=0 (MajorK)"
            )
        if (beta, linear_beta) != (4.0, 25.0):
            raise ValueError("SiTU requires beta=4.0 and linear_beta=25.0")
        if not isinstance(enable_pdl, bool):
            raise ValueError("enable_pdl must be a bool")
        self.device = g1_w.device
        _check_device(self.device)
        require_flashinfer_073()
        try:
            from flashinfer.fused_moe import prims_ts_fp4_block_scale_routed_moe
            from flashinfer.tllm_enums import ActivationType
        except ImportError as exc:
            raise ImportError(
                f"Missing FlashInfer 0.7.3 Prims-TS API: {exc}"
            ) from exc

        weights = shuffled_situ_weight_view(g1_w, g1_s, g2_w, g2_s)
        local, self.hidden, packed_inter = g2_w.shape
        if not (
            0 <= expert_start <= num_experts - local
            and 1 <= top_k <= num_experts
        ):
            raise ValueError(
                "invalid local expert range or top_k for num_experts"
            )
        self.top_k = top_k
        self._op = prims_ts_fp4_block_scale_routed_moe
        self._kwargs = dict(
            **weights,
            gemm1_clamp_limit=None,
            activation_type=ActivationType.Situ.value,
            routing_bias=None,
            gemm1_bias=None,
            gemm2_bias=None,
            num_experts=num_experts,
            top_k=top_k,
            n_group=None,
            topk_group=None,
            intermediate_size=2 * packed_inter,
            local_expert_offset=expert_start,
            local_num_experts=local,
            routed_scaling_factor=None,
            weight_layout=0,
            do_finalize=True,
            enable_pdl=enable_pdl,
        )
        logger.debug(
            "Bound Prims-TS decode weights for %d local experts", local
        )

    def __call__(self, latent_q, latent_sf, topk_ids, topk_weights, out):
        if latent_q.ndim != 2 or not latent_q.shape[0]:
            raise ValueError("latent_q requires nonempty [T, H]")
        tokens = latent_q.shape[0]
        for name, tensor, width, dtypes in (
            ("latent_q", latent_q, self.hidden, (_FP8,)),
            ("latent_sf", latent_sf, self.hidden // 32, (torch.uint8, _FP8)),
            ("topk_ids", topk_ids, self.top_k, (torch.int32,)),
            ("topk_weights", topk_weights, self.top_k, (torch.float32,)),
            ("out", out, self.hidden, (torch.bfloat16,)),
        ):
            _check_tensor(name, tensor, (tokens, width), dtypes, self.device)
        try:
            self._op(
                topk_ids=(topk_ids, topk_weights),
                hidden_states=latent_q,
                hidden_states_scale=latent_sf.view(_FP8),
                output=out,
                **self._kwargs,
            )
        except RuntimeError as exc:
            # 0.7.3 reports its negative support predicate as a RuntimeError.
            if str(exc).startswith(
                "Config not supported by Prims-TS MXFP4xMXFP8 kernel ("
            ):
                raise NotImplementedError(str(exc)) from exc
            raise
        return out


class CuteDslMxfp4RoutedRunner:
    """FlashInfer 0.7.3 cannot execute the store layout and activation together."""

    def __init__(
        self, g1_w, g1_s, g2_w, g2_s, *, num_experts, top_k, expert_start=0
    ):
        require_flashinfer_073()
        raise NotImplementedError(
            "FlashInfer 0.7.3 CuTe DSL W4A8 does not support SiTU. It requires "
            "64-row gate/up interleaving and MMA-layout scales, incompatible with "
            "BatchGen's tile-128 shuffled MajorK weights and interleaved scales."
        )
