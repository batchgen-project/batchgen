"""Architecture-selected FP8 indexer projections, shared by eager and graphs.

Hopper retains its per-row WGMMA projection. Blackwell uses checkpoint block
scales prepared at load time with native DeepGEMM; no Hopper extension is
involved. Backend selection and weight construction happen at initialization.
"""
from __future__ import annotations

import torch


class DeepGemmIndexerBackend:
    def __init__(self):
        import deep_gemm
        if not callable(getattr(deep_gemm, "fp8_gemm_nt", None)):
            raise RuntimeError("Blackwell indexer requires deep_gemm.fp8_gemm_nt")
        self.gemm = deep_gemm.fp8_gemm_nt

    def weights(self, weight, scale, *, query=False):
        from .indexer_wk_proj_deepgemm import IndexerWkDeepGemmWeights
        return ReleasableWeights(IndexerWkDeepGemmWeights(weight, scale))

    def scratch(self, rows, width, *, device):
        data = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=device)
        scales = torch.ones((width // 128, (rows + 3) // 4 * 4),
                             dtype=torch.float32, device=device).t()[:rows]
        return data, scales, None

    def project_out(self, hidden, weights, data, scales, descriptor, out,
                    num_valid_tokens=None):
        from batchgen_kernels.triton.fp8_quantize import _per_token_blocked_quantize_1d_kernel
        rows, width = hidden.shape
        blocks = width // 128
        if data.shape != hidden.shape or out.shape != (rows, weights.N):
            raise ValueError("indexer projection scratch/output shape mismatch")
        if width != weights.K or not hidden.is_contiguous():
            raise ValueError("indexer projection requires contiguous matching input")
        _per_token_blocked_quantize_1d_kernel[(rows,)](
            hidden, scales, data, num_valid_tokens if num_valid_tokens is not None else scales,
            rows, width, 128, blocks, 1 << (blocks - 1).bit_length(),
            *hidden.stride(), *scales.stride(), *data.stride(),
            HAS_VALID_TOKENS=num_valid_tokens is not None, USE_UE8M0=True, num_warps=4, num_stages=2,
        )
        self.gemm((data, scales), (weights.w_fp8, weights.w_scale), out)
        return out


class ReleasableWeights:
    """Keep geometry after the merged query operand takes over storage."""
    def __init__(self, inner):
        self.inner = inner
        self.N, self.K = inner.N, inner.K

    @property
    def released(self):
        return self.inner is None

    def release(self):
        if self.inner is None:
            return 0
        size = sum(t.numel() * t.element_size() for t in (self.inner.w_fp8, self.inner.w_scale))
        self.inner = None
        return size

    def _require(self):
        if self.inner is None:
            raise RuntimeError("indexer projection operand was released for merged query projection")
        return self.inner

    @property
    def w_fp8(self):
        return self._require().w_fp8

    @property
    def w_scale(self):
        return self._require().w_scale


class HopperIndexerBackend:
    def __init__(self):
        from .fused_indexer_kv_proj_cuda import build_module
        self.module = build_module()

    def weights(self, weight, scale, *, query=False):
        from .fused_indexer_kv_proj_cuda import FP8IndexerWeightsCUDA
        from .fused_indexer_score import FP8WqbWeightsCUDA
        expanded = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
        bf16 = (weight.float() * expanded[:weight.shape[0], :weight.shape[1]]).bfloat16()
        cls = FP8WqbWeightsCUDA if query else FP8IndexerWeightsCUDA
        return cls(bf16, self.module)

    def scratch(self, rows, width, *, device):
        from .fused_indexer_kv_proj_cuda import make_fp8_activation_scratch
        return make_fp8_activation_scratch(rows, width, self.module, device=device)

    def project_out(self, hidden, weights, data, scales, descriptor, out,
                    num_valid_tokens=None):
        from .fused_indexer_kv_proj_cuda import cuda_wk_proj_gemm_only_out
        return cuda_wk_proj_gemm_only_out(hidden, weights, self.module, data, scales,
                                          descriptor, out, num_valid_tokens)


def build_backend(device):
    major, minor = torch.cuda.get_device_capability(device)
    if major == 10:
        return DeepGemmIndexerBackend()
    if major == 9:
        return HopperIndexerBackend()
    raise RuntimeError(f"FP8 indexer projection unsupported on sm_{major}{minor}")


def make_fp8_activation_scratch(rows, width, backend, *, device):
    return backend.scratch(rows, width, device=device)


def project_out(hidden, weights, backend, data, scales, descriptor, out,
                num_valid_tokens=None):
    return backend.project_out(hidden, weights, data, scales, descriptor, out,
                               num_valid_tokens)


def project(hidden, weights, backend):
    hidden = hidden.contiguous()
    scratch = backend.scratch(hidden.shape[0], hidden.shape[1], device=hidden.device)
    out = torch.empty((hidden.shape[0], weights.N), dtype=torch.bfloat16, device=hidden.device)
    return project_out(hidden, weights, backend, *scratch, out)
