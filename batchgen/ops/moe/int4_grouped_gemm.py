"""Fused INT4 W4A16 dequantization and grouped GEMM for Kimi K2.5 MoE layers.

This module implements fused dequantization of INT4 weights during matrix
multiplication, avoiding the memory overhead of materializing full BF16 weights.

INT4 W4A16 Format (compressed-tensors pack-quantized, symmetric):
- 32 INT4 values per scale group (group_size=32), packed in 16 bytes
- Packing: 2 INT4 values per uint8 (low nibble first, high nibble second)
- INT4 range: signed [-8, +7] (4-bit two's complement)
- Scales: bf16, one per group of 32 elements
- Activations: BF16 (untouched — no activation quantization)

Key differences from MXFP4 (GPT-OSS):
- No FP4 lookup table — simple integer sign-extend
- No ldexp — direct bf16 multiply with bf16 scale
- Scales are bf16 (not uint8 exponents)
- Activations stay BF16 (not quantized to FP8)
- SiLU activation (not OpenAI SwiGLU with alpha/clamping)
"""


import torch

from batchgen.ops.activation import silu_mul
import triton

from batchgen_kernels.triton.int4_grouped_gemm import fused_int4_grouped_gemm_kernel_3d

# Import shared MoE utilities (format-agnostic)
from batchgen.ops.moe.mxfp4_grouped_gemm import (
    moe_token_dispatch,
    reshape_to_3d_expert_layout,
    gather_from_3d_expert_layout,
    setup_expert_weight_pointers as setup_expert_weight_pointers,
)

# INT4 configuration
INT4_GROUP_SIZE = 32  # INT4 values per scale
INT4_PACKED_BLOCK_SIZE = 16  # Bytes per scale group (32 values / 2 per byte)


# =============================================================================
# Python Launchers
# =============================================================================

def grouped_int4_gemm_3d(
    hidden_3d: torch.Tensor,          # [E, M_max, K] BF16
    weight_ptrs: torch.Tensor,        # [num_experts] int64
    scale_ptrs: torch.Tensor,         # [num_experts] int64
    expert_counts: torch.Tensor,      # [num_experts] int32
    N: int,                           # Output dimension
    weight_ref: torch.Tensor,         # Reference weight for strides [N, K//2] uint8
    scale_ref: torch.Tensor,          # Reference scale for strides [N, K//32] bf16
    BLOCK_M: int = 64,
    BLOCK_N: int = 64,
    BLOCK_K: int = 32,  # Fixed at 32 to match INT4 scale granularity
) -> torch.Tensor:
    """Launch grouped INT4 W4A16 GEMM kernel with 3D layout.

    The kernel uses 32-wide K blocks internally to align with INT4 scale groups.

    Args:
        hidden_3d: Input tensor [E, M_max, K] in BF16
        weight_ptrs: Pointer array [num_experts] to packed weight tensors [N, K//2] uint8
        scale_ptrs: Pointer array [num_experts] to scale tensors [N, K//32] bf16
        expert_counts: Token counts per expert [num_experts]
        N: Output dimension (number of output features)
        weight_ref: Reference weight tensor for computing strides
        scale_ref: Reference scale tensor for computing strides

    Returns:
        output_3d: [E, M_max, N] in BF16
    """
    num_experts = hidden_3d.shape[0]
    M_max = hidden_3d.shape[1]
    K = hidden_3d.shape[2]
    device = hidden_3d.device

    if expert_counts.dtype != torch.int32:
        expert_counts = expert_counts.to(torch.int32)

    output_3d = torch.empty(num_experts, M_max, N, dtype=torch.bfloat16, device=device)

    # Grid: (num_experts, cdiv(N, BLOCK_N))
    grid = (num_experts, triton.cdiv(N, BLOCK_N))

    fused_int4_grouped_gemm_kernel_3d[grid](
        hidden_3d,
        weight_ptrs, scale_ptrs,
        expert_counts,
        output_3d,
        M_max, N, K,
        hidden_3d.stride(0), hidden_3d.stride(1), hidden_3d.stride(2),
        weight_ref.stride(0), weight_ref.stride(1),
        scale_ref.stride(0), scale_ref.stride(1),
        output_3d.stride(0), output_3d.stride(1), output_3d.stride(2),
        1,  # stride_ptrs (contiguous pointer array)
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        num_warps=8,
    )

    return output_3d


@torch.inference_mode()
def fused_int4_single_gemm(
    lhs: torch.Tensor,
    rhs_packed: torch.Tensor,
    rhs_scales: torch.Tensor,
    bias: torch.Tensor = None,
) -> torch.Tensor:
    """INT4 W4A16 dequantization + GEMM for single expert.

    Uses unfused path: dequant INT4→BF16 then standard BF16 matmul.
    This is used for non-persistent experts loaded on-demand.

    Computes: output = lhs @ dequant(rhs).T + bias

    Args:
        lhs: Input activations [M, K] in BF16
        rhs_packed: Packed INT4 weights [N, K//2] in uint8
        rhs_scales: Scales [N, K//32] in bf16
        bias: Optional bias [N] in BF16

    Returns:
        Output tensor [M, N] in BF16
    """
    assert lhs.dtype == torch.bfloat16, f"lhs must be BF16, got {lhs.dtype}"
    assert rhs_packed.dtype == torch.uint8, f"rhs_packed must be uint8, got {rhs_packed.dtype}"
    assert rhs_scales.dtype == torch.bfloat16, f"rhs_scales must be bf16, got {rhs_scales.dtype}"

    from batchgen.ops.quantization.int4 import int4_dequantize

    # Dequantize INT4 → BF16
    weight_bf16 = int4_dequantize(rhs_packed, rhs_scales, dtype=torch.bfloat16)

    # Standard BF16 matmul
    output = torch.mm(lhs, weight_bf16.T)

    if bias is not None:
        output = output + bias

    return output


# =============================================================================
# INT4 MoE Forward (3D Layout, Single Kernel Per Stage)
# =============================================================================

def grouped_int4_moe_forward_3d(
    hidden_states: torch.Tensor,          # [batch*seq, hidden]
    topk_indices: torch.Tensor,           # [batch*seq, num_experts_per_tok]
    topk_weights: torch.Tensor,           # [batch*seq, num_experts_per_tok]
    # Pre-computed pointer arrays (from setup_expert_weight_pointers)
    gate_ptrs: torch.Tensor,              # [num_experts] int64
    gate_scale_ptrs: torch.Tensor,
    up_ptrs: torch.Tensor,
    up_scale_ptrs: torch.Tensor,
    down_ptrs: torch.Tensor,
    down_scale_ptrs: torch.Tensor,
    # Reference weights for strides (any expert's weight works)
    gate_weight_ref: torch.Tensor,        # [N_inter, hidden//2] uint8
    gate_scale_ref: torch.Tensor,         # [N_inter, hidden//32] bf16
    up_weight_ref: torch.Tensor,
    up_scale_ref: torch.Tensor,
    down_weight_ref: torch.Tensor,        # [hidden, N_inter//2] uint8
    down_scale_ref: torch.Tensor,         # [hidden, N_inter//32] bf16
    num_experts: int = 384,
) -> torch.Tensor:
    """Grouped INT4 W4A16 MoE forward with 3D layout (DeepSeek-V3 pattern).

    Single kernel launch per projection stage, processing all experts in parallel.

    Kernel launches per MoE layer:
    - Before (per-expert loop): 384 experts x 3 projections = 1152 launches
    - After (grouped 3D): 3 launches (gate, up, down)

    Activation: SiLU gating — silu(gate) * up (standard DeepSeek-V3 style).
    No clamping or custom SwiGLU alpha (that's GPT-OSS specific).

    Args:
        hidden_states: Input [batch*seq, hidden] in BF16
        topk_indices: Expert indices [batch*seq, num_experts_per_tok]
        topk_weights: Routing weights [batch*seq, num_experts_per_tok]
        gate_ptrs, gate_scale_ptrs: Pointer arrays for gate projection
        up_ptrs, up_scale_ptrs: Pointer arrays for up projection
        down_ptrs, down_scale_ptrs: Pointer arrays for down projection
        gate_weight_ref, etc.: Reference tensors for computing strides
        num_experts: Number of experts (default 384 for K2.5)

    Returns:
        Output [batch*seq, hidden] in BF16
    """
    num_tokens, hidden_size = hidden_states.shape
    device = hidden_states.device

    # Intermediate dimension from reference weights
    N_intermediate = gate_weight_ref.shape[0]

    # Step 1: Dispatch tokens to experts (sort by expert)
    sorted_hidden, expert_offsets, original_indices, original_k, routing_weights = moe_token_dispatch(
        hidden_states, topk_indices, topk_weights, num_experts
    )

    total_tokens_routed = sorted_hidden.shape[0]

    # Per-expert token counts
    expert_counts = (expert_offsets[1:] - expert_offsets[:-1]).to(torch.int32)

    # Step 2: Reshape to 3D layout [E, M_max, K]
    hidden_3d, M_max = reshape_to_3d_expert_layout(sorted_hidden, expert_counts, num_experts)

    # Step 3: Gate projection (SINGLE kernel for all experts)
    gate_out_3d = grouped_int4_gemm_3d(
        hidden_3d, gate_ptrs, gate_scale_ptrs, expert_counts,
        N_intermediate, gate_weight_ref, gate_scale_ref
    )

    # Step 4: Up projection (SINGLE kernel for all experts)
    up_out_3d = grouped_int4_gemm_3d(
        hidden_3d, up_ptrs, up_scale_ptrs, expert_counts,
        N_intermediate, up_weight_ref, up_scale_ref
    )

    # Step 5: SiLU gating activation (DeepSeek-V3 / K2.5 style)
    # silu(gate) * up — standard MoE activation, no clamping
    intermediate_3d = silu_mul(gate_out_3d, up_out_3d)

    # Step 6: Down projection (SINGLE kernel for all experts)
    output_3d = grouped_int4_gemm_3d(
        intermediate_3d, down_ptrs, down_scale_ptrs, expert_counts,
        hidden_size, down_weight_ref, down_scale_ref
    )

    # Step 7: Gather back from 3D to sorted 1D
    sorted_output = gather_from_3d_expert_layout(output_3d, expert_counts, total_tokens_routed)

    # Step 8: Scatter back to original order with routing weights
    output = torch.zeros(num_tokens, hidden_size, dtype=hidden_states.dtype, device=device)
    weighted_output = sorted_output * routing_weights.unsqueeze(-1)
    output.scatter_add_(0, original_indices.unsqueeze(-1).expand_as(weighted_output), weighted_output)

    return output


# =============================================================================
# Single-Expert INT4 MLP Forward (for non-persistent experts)
# =============================================================================

def int4_mlp_forward(
    x: torch.Tensor,
    gate_packed: torch.Tensor,
    gate_scales: torch.Tensor,
    up_packed: torch.Tensor,
    up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
) -> torch.Tensor:
    """Single expert MLP forward with INT4 W4A16 weights.

    Implements: down(silu(gate(x)) * up(x))

    Uses unfused path: dequant + BF16 matmul per projection.

    Args:
        x: Input [M, hidden] in BF16
        gate_packed, gate_scales: Gate projection weights (INT4 packed + bf16 scales)
        up_packed, up_scales: Up projection weights
        down_packed, down_scales: Down projection weights

    Returns:
        Output [M, hidden] in BF16
    """
    original_shape = x.shape
    if x.dim() > 2:
        x = x.view(-1, x.shape[-1])

    # Gate and Up projections
    gate_out = fused_int4_single_gemm(x, gate_packed, gate_scales)
    up_out = fused_int4_single_gemm(x, up_packed, up_scales)

    # SiLU gating (DeepSeek-V3 / K2.5 style)
    intermediate = silu_mul(gate_out, up_out)

    # Down projection
    output = fused_int4_single_gemm(intermediate, down_packed, down_scales)

    if len(original_shape) > 2:
        output = output.view(*original_shape[:-1], -1)

    return output
