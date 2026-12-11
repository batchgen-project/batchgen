"""Transaction-local metadata validation for speculative fused KDA storage."""
from __future__ import annotations

import torch

MODULE_CONTRACT = {
    "purpose": "Validate fused verify geometry and storage independently of token steps.",
    "state_lifetime": "round",
    "owned_mutable_state": ("FusedVerifyValidation.coverage",),
    "allowed_collaborators": ("batchgen_kernels.attention.kda_fused_decode",),
}


def storage_id(tensor):
    return tensor.untyped_storage()._cdata


def tensor_layout(tensor):
    if tensor is None:
        return None
    return (tensor.shape, tensor.stride(), tensor.dtype, tensor.device,
            tensor.data_ptr() % 16)


class FusedVerifyValidation:
    """Check whole checkpoint allocations once, then distinct kernel layouts.

    PyTorch's overlap predicate conservatively treats any shared storage as an
    overlap. Comparing storage identities preserves that invariant for dynamic
    projections without repeating checkpoint x source checks for every layer.
    Storage references stay alive for the transaction, preventing ID reuse.
    """

    def __init__(self, workspace, pools, batch, width):
        self.coverage = {}
        self.checkpoints = workspace.tensors()
        self.pools = pools
        self.checkpoint_storage = {storage_id(t) for t in self.checkpoints}
        for i, (checkpoint, pool) in enumerate(zip(self.checkpoints, pools)):
            if any(torch._C._overlaps(checkpoint, t)
                   for t in (*pools, *self.checkpoints[:i])):
                raise ValueError("checkpoint buffers must have independent storage")
            if (checkpoint.shape != (pool.shape[0], batch, width, *pool.shape[2:])
                    or checkpoint.dtype != pool.dtype or checkpoint.device != pool.device):
                raise ValueError("checkpoint workspace does not match the verify geometry")

    def check_sources(self, tensors):
        if any(storage_id(t) in self.checkpoint_storage for t in tensors):
            raise ValueError("checkpoint buffers must have independent storage")

    def coverage_gap(self, check, tensors):
        key = tuple(tensor_layout(t) for t in tensors)
        if key not in self.coverage:
            self.coverage[key] = check(*tensors)
        return self.coverage[key]


def bind_fused_verify_decode():
    """Resolve the AOT entry once; the caller validates every distinct layout.

    The public one-token wrapper repeats coverage checks by design. Verify
    owns a validated multi-token transaction and can bind the same native
    entry without repeating those host metadata checks at every token.
    """
    from batchgen_kernels.attention.kda_fused_decode import _get_ext, DEFAULT_VERSION

    native = _get_ext().kda_fused_decode_forward

    def decode(*tensors, scale, onorm_eps, lower_bound):
        return native(*tensors, float(scale), float(onorm_eps),
                      float(lower_bound) if lower_bound is not None else 0.0,
                      lower_bound is not None, DEFAULT_VERSION)

    return decode
