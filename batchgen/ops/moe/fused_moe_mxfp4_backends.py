"""BatchGen's native routed decode over resident, shuffled MXFP4 expert shards."""

import torch

from batchgen_kernels.moe import mxfp4_decode


class BatchGenSm100Mxfp4RoutedRunner:
    """Finalize MXFP8 x MXFP4 SiTU into a caller-owned BF16 buffer.

    Prepare one runner per concurrent execution and retain it for the lifetime
    of any graph captured with it. Expert IDs are global, including in EP mode.
    """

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
        max_tokens=512,
        workspace=None,
    ):
        self._plan = mxfp4_decode.prepare(
            g1_w,
            g1_s,
            g2_w,
            g2_s,
            num_experts=num_experts,
            top_k=top_k,
            expert_start=expert_start,
            max_tokens=max_tokens,
            workspace=workspace,
        )

    def __call__(self, latent_q, latent_sf, topk_ids, topk_weights, out):
        if latent_sf.dtype == torch.float8_e4m3fn:
            latent_sf = latent_sf.view(torch.uint8)
        self._plan.run(latent_q, latent_sf, topk_ids, topk_weights, out)
        return out

    def route(self, topk_ids):
        """Start routing; order run_routed or run_routed_gemm after this call."""
        self._plan.route(topk_ids)

    def gate_and_route_native(
        self, front_logits, bias, routed_scaling_factor, num_valid_tokens,
        topk_indices, topk_weights,
    ):
        """Select experts and build routing in one prepared native launch."""
        self._plan.gate_and_route(
            front_logits, bias, routed_scaling_factor, num_valid_tokens,
            topk_indices, topk_weights,
        )

    def run_routed(
        self, q, sf, ids, weights, out, *, ipc=None, norm=None, eps=1e-6,
        trigger_after_push=False,
    ):
        """Consume routing once, before another layer uses the shared scratch."""
        self._plan.run_routed(
            q, sf, ids, weights, out, ipc.native if ipc else None, norm, eps,
            trigger_after_push,
        )
        return out

    def run_routed_gemm(self, q, sf, ids, weights, reserve_sms: int = 0):
        """Run local GEMMs; retain IDs, weights and scratch until finalization."""
        self._plan.run_routed_gemm(q, sf, ids, weights, reserve_sms)

    def finalize_routed(
        self, ids, weights, out, *, ipc=None, norm=None, eps=1e-6,
        trigger_after_push=False,
    ):
        """Finalize once after GEMMs and any preceding peer collectives finish."""
        self._plan.finalize_routed(
            ids, weights, out, ipc.native if ipc else None, norm, eps,
            trigger_after_push,
        )
        return out
