"""Shifted hyper-connections for V4.1 Flash.

Apply the incoming pre-mix to the current sublayer input. Only the new pre-mix
travels to the next sublayer. The new post and combination matrix are consumed
immediately with the current residual. All token dimensions are preserved.
"""

import torch
import torch.nn.functional as F

MODULE_CONTRACT = {
    "purpose": "Expose shifted HC serving operations and eager references.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.model",
        "batchgen.models.deepseek.deepseekv41_flash.serving_csa2",
        "batchgen_kernels.triton.dsv41_hc",
    ),
}


def _kernels(x):
    if not x.is_cuda:
        raise RuntimeError("shifted HC serving requires CUDA")
    if torch.cuda.get_device_capability(x.device)[0] < 9:
        raise RuntimeError("shifted HC serving requires SM90 or newer")
    try:
        from batchgen_kernels.triton import dsv41_hc
    except ImportError as exc:
        raise RuntimeError("shifted HC serving requires Triton") from exc
    return dsv41_hc


def hc_mixes(x, hc_fn, hc_scale, hc_base):
    """Return FP32 pre, post and comb for a BF16 stream [..., 4, 5120]."""
    return _kernels(x).dsv41_hc_mixes(x, hc_fn, hc_scale, hc_base)


def hc_pre(x, pre_mix):
    """Collapse four streams with the previous sublayer's pre-mix."""
    return _kernels(x).dsv41_hc_pre(x, pre_mix)


def hc_pre_rms(x, pre, weight, eps):
    """Round the incoming stream reduction to BF16 before normalization."""
    if x.device.type == "cpu":
        from .serving_csa2 import rms

        return rms(reference_hc_pre(x, pre), weight, eps)
    return _kernels(x).dsv41_hc_pre_rms(x, pre, weight, eps)


def hc_post(x, residual, post, comb):
    """Combine a sublayer's BF16 output and residual into four BF16 streams."""
    return _kernels(residual).dsv41_hc_post(x, residual, post, comb)


def hc_post_pre_rms(x, residual, post, comb, next_pre, next_weight, eps):
    """Return the rounded residual streams and the next normalized input."""
    if residual.device.type == "cpu":
        h = reference_hc_post(x, residual, post, comb)
        return h, hc_pre_rms(h, next_pre, next_weight, eps)
    return _kernels(residual).dsv41_hc_post_pre_rms(
        x, residual, post, comb, next_pre, next_weight, eps
    )


def hc_post_pre_rms_mixes(
    x, residual, post, comb, next_pre, next_weight, eps, next_fn, next_scale, next_base
):
    """Compute the next mixes from the rounded post streams."""
    if residual.device.type == "cpu":
        h = reference_hc_post(x, residual, post, comb)
        return (
            h,
            hc_pre_rms(h, next_pre, next_weight, eps),
            *reference_hc_mixes(h, next_fn, next_scale, next_base),
        )
    return _kernels(residual).dsv41_hc_post_pre_rms_mixes(
        x, residual, post, comb, next_pre, next_weight, eps, next_fn, next_scale, next_base
    )


def reference_hc_split_sinkhorn(mixes, hc_scale, hc_base):
    """Eager reference. The first of the 20 row steps is a softmax."""
    from .model import hc_split_sinkhorn

    return hc_split_sinkhorn(
        mixes.float(),
        hc_scale.float(),
        hc_base.float(),
        hc_mult=4,
        sinkhorn_iters=20,
        eps=1e-6,
    )


def reference_hc_mixes(x, hc_fn, hc_scale, hc_base):
    """Eager reference. One RMS statistic spans all four copies per token."""
    xf = x.flatten(-2).float()
    inv = torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-20)
    mixes = F.linear(xf, hc_fn.float()) * inv
    return reference_hc_split_sinkhorn(mixes, hc_scale, hc_base)


def reference_hc_pre(x, pre_mix):
    """Eager reference for the incoming stream reduction."""
    return (x.float() * pre_mix.float().unsqueeze(-1)).sum(-2).bfloat16()


def reference_hc_post(x, residual, post, comb):
    """Eager reference with comb indexed by input copy, then output copy."""
    copies = residual.float().unsqueeze(-2)
    mixed = (comb.float().unsqueeze(-1) * copies).sum(-3)
    branch = post.float().unsqueeze(-1) * x.float().unsqueeze(-2)
    return (branch + mixed).bfloat16()
