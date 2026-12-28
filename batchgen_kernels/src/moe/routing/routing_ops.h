/*
 * GPT-OSS-120B MoE Routing CUDA Kernels.
 *
 * Declarations for gate, dispatch, and reduce CUDA kernels.
 * These are CUDA equivalents of the Triton routing kernels
 * for benchmarking comparison.
 */

#pragma once

#include <torch/extension.h>
#include <vector>

// Gate: fused top-k selection + softmax
// Input:  router_logits [N, E] FP32
// Output: topk_indices [N, K] int32, topk_weights [N, K] FP32
std::vector<torch::Tensor> gate_topk_softmax_cuda(
    torch::Tensor router_logits,
    int k,
    torch::Tensor topk_indices,   // optional pre-allocated
    torch::Tensor topk_weights,   // optional pre-allocated
    int64_t num_valid_tokens = -1 // -1 = process all N
);

// Dispatch: count+prefix_sum + gather (2 fused kernels)
// Input:  x [N, H] BF16, topk_indices [N, K] int32
// Output: dispatched_x, expert_counts, expert_offsets, topk_pos
std::vector<torch::Tensor> dispatch_count_gather_cuda(
    torch::Tensor x,
    torch::Tensor topk_indices,
    int64_t expert_start,
    int64_t num_local_experts,
    // Pre-allocated outputs (optional)
    torch::Tensor expert_counts,
    torch::Tensor expert_offsets,
    torch::Tensor expert_counters,
    torch::Tensor dispatched_x,
    torch::Tensor topk_pos,
    int64_t num_valid_tokens = -1  // -1 = process all N
);

// Router epilogue: fused BF16 bias add + BF16→FP32 cast
// Input:  logits [N, E] BF16, bias [E] BF16 (or empty)
// Output: output [N, E] FP32
void router_bias_cast_cuda(
    torch::Tensor logits,
    torch::Tensor bias,
    torch::Tensor output
);

// Gate: fused sigmoid + top-k + normalize + scale (K2.5, K3)
// Input:  router_logits [N, E] FP32 (row stride may exceed E),
//         e_score_correction [E] FP32
// Output: topk_indices [N, K] int32, topk_weights [N, K] FP32
std::vector<torch::Tensor> gate_sigmoid_topk_cuda(
    torch::Tensor router_logits,
    torch::Tensor e_score_correction,
    int k,
    float routed_scaling_factor,
    torch::Tensor topk_indices,       // optional pre-allocated
    torch::Tensor topk_weights,       // optional pre-allocated
    torch::Tensor num_valid_tokens,   // optional device int32 scalar; rows beyond
                                      // it get idx=-1 / weight=0. An undefined or
                                      // empty tensor means "all rows"; the Python
                                      // binding exposes this as c10::optional.
    torch::Tensor latent_out,         // optional [N, L] BF16 pre-allocated: K3's
                                      // latent suffix of the same fused GEMM row,
                                      // cast in place. Undefined/empty disables it.
    int64_t latent_offset,            // column where the latent suffix starts
    torch::Tensor rank_token_counts,  // optional device int64 [R]: the EP
                                      // all-gathered padding shape, R blocks of
                                      // rows_per_rank rows each live up to
                                      // rank_token_counts[r]. Mutually exclusive
                                      // with num_valid_tokens.
    int64_t rows_per_rank             // rows per rank block; 0 without the above
);

// Gate, one warp per token (E <= 256): byte-identical routing to
// gate_sigmoid_topk_cuda from a 32-thread CTA (<= 64 registers per thread),
// launched as a programmatic dependent launch (it waits for the preceding
// kernel inside the grid, so the result equals a plain launch's).
// Output: topk_indices [N, K] int32 OR int64 (caller-allocated, contiguous),
//         topk_weights [N, K] FP32 (caller-allocated, contiguous)
std::vector<torch::Tensor> gate_sigmoid_topk_warp_cuda(
    torch::Tensor router_logits,
    torch::Tensor e_score_correction,
    int k,
    float routed_scaling_factor,
    torch::Tensor topk_indices,
    torch::Tensor topk_weights,
    torch::Tensor num_valid_tokens,   // optional, as gate_sigmoid_topk_cuda
    torch::Tensor rank_token_counts,  // optional, as gate_sigmoid_topk_cuda
    int64_t rows_per_rank             // 0 without rank_token_counts
);

// Fused BF16 router + vectorized MXFP8 latent quantization (PDL):
// Reads BF16 router_logits_bf16 [N, E] (row stride >= latent_offset + L) and
// writes topk_indices [N, K] int32, topk_weights [N, K] FP32, plus MXFP8
// latent_q_out [N, L] float8_e4m3fn and latent_sf_out [N, L/32] uint8.
std::vector<torch::Tensor> gate_sigmoid_topk_mxfp8_bf16_cuda(
    torch::Tensor router_logits_bf16,
    torch::Tensor e_score_correction,
    int k,
    float routed_scaling_factor,
    torch::Tensor topk_indices,
    torch::Tensor topk_weights,
    torch::Tensor num_valid_tokens,
    torch::Tensor latent_q_out,
    torch::Tensor latent_sf_out,
    int64_t latent_offset,
    torch::Tensor latent_gathered_bf16
);

// Decoupled uint64 bitonic-merge BF16 router (E <= 1024, K = 16, PDL).
std::vector<torch::Tensor> gate_sigmoid_topk_bf16_bitonic_cuda(
    torch::Tensor router_logits_bf16,
    torch::Tensor e_score_correction,
    int k,
    float routed_scaling_factor,
    torch::Tensor topk_indices,
    torch::Tensor topk_weights,
    torch::Tensor num_valid_tokens
);

// Multi-CTA rank-major gathered BF16 -> MXFP8 + UE8M0 quantizer (PDL).
void mxfp8_quant_gathered_bf16_cuda(
    torch::Tensor latent_gathered_bf16,
    torch::Tensor num_valid_tokens,
    torch::Tensor latent_q_out,
    torch::Tensor latent_sf_out
);

// Fused RMSNorm(full L) + rank-slice + row-sharded up_proj + shared_add (M in {1, 2}, PDL).
void fused_rmsnorm_up_proj_add_cuda(
    torch::Tensor routed_full,
    torch::Tensor norm_weight,
    torch::Tensor up_weight,
    torch::Tensor shared_out,
    torch::Tensor out,
    float eps,
    int64_t lo
);

void build_trtllm_moe_routing_metadata_pdl_cuda(
    torch::Tensor topk_indices, torch::Tensor topk_weights, torch::Tensor expert_weights,
    torch::Tensor expanded_idx_to_permuted_idx, torch::Tensor permuted_idx_to_token_idx,
    torch::Tensor cta_idx_xy_to_batch_idx, torch::Tensor cta_idx_xy_to_mn_limit,
    torch::Tensor num_tokens_per_expert, torch::Tensor num_non_exiting_ctas,
    torch::Tensor total_num_padded_tokens, int64_t num_experts, int64_t local_expert_offset,
    int64_t num_local_experts, int64_t tile_tokens);

void extract_strided_bf16_pdl_cuda(torch::Tensor src, torch::Tensor dst, int64_t col_offset);

// PDL RMSNorm(full L) writing only the contiguous rank slice [lo : lo + cols).
void rmsnorm_slice_pdl_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor out,
    float eps,
    int64_t lo
);

// PDL BF16 SiTU-and-multiply ([M, 2*d] -> [M, d]), emitting launch_dependents for shared_down.
void situ_and_mul_pdl_cuda(
    torch::Tensor x,
    torch::Tensor out,
    float beta,
    bool has_linear_beta,
    float linear_beta
);

// PDL BF16 x * sigmoid(gate) -> out, emitting launch_dependents for o_proj.
void fused_sigmoid_mul_pdl_cuda(
    torch::Tensor x,
    torch::Tensor gate,
    torch::Tensor out
);

// Exact FP32 quotient reduction with first-index and first-NaN argmax semantics.
torch::Tensor sampling_div_argmax_cuda(torch::Tensor probs, torch::Tensor q);

// Single-pass sampling probability validator + in-place bad-row mask to 1.0.
torch::Tensor sampling_validate_and_mask_cuda(torch::Tensor probs);

// Split-V 2-pass PDL fused argmax + temp-scale + softmax + validate/mask.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
sampling_splitv_softmax_validate_cuda(torch::Tensor logits, torch::Tensor temps);

// Vectorized Split-V PDL fused softmax + validate + exponential-race draw.
std::tuple<torch::Tensor, torch::Tensor>
sampling_splitv_softmax_draw_cuda(torch::Tensor logits, torch::Tensor temps, torch::Tensor q);

// Coalesced 128-bit PDL transpose [G, B, C] -> [B, G*C] for gathered BF16 logits.
torch::Tensor assemble_gathered_logits_bf16_cuda(torch::Tensor gathered);

// GLM-5 router GEMM: BF16 hidden x BF16 weight^T -> FP32 logits.
// Uses device-side rank_token_counts for graph-stable rank-major padding masks.
torch::Tensor glm5_router_gemm_cuda(
    torch::Tensor hidden_states,   // [N, H] BF16
    torch::Tensor router_weight,   // [E, H] BF16
    torch::Tensor rank_token_counts, // [world_size] int64 or empty
    torch::Tensor output,          // [N, E] FP32 pre-allocated (optional)
    int64_t bucket_size,
    int64_t world_size
);

// Fused Gate: WGMMA GEMM + bias + TopK + Softmax (SM90a, 2 kernels)
// Requires FusedGateContext for cached weight transpose + TMA descriptors.
int64_t create_fused_gate_context(
    torch::Tensor router_weight,    // [E, K_dim] BF16 (nn.Linear weight)
    torch::Tensor router_bias,      // [E] BF16 (or empty)
    int topk
);

void destroy_fused_gate_context(int64_t ctx_ptr);

// Pre-create TMA descriptor for input buffer (call before CUDA graph capture)
void fused_gate_warmup(int64_t ctx_ptr, torch::Tensor hidden_states);

torch::Tensor fused_router_forward(
    int64_t ctx_ptr,
    torch::Tensor hidden_states,     // [N, K_dim] BF16
    torch::Tensor logits,            // [N, E] FP32 pre-allocated (optional)
    int64_t num_valid_tokens = -1
);

std::vector<torch::Tensor> fused_gate_forward(
    int64_t ctx_ptr,
    torch::Tensor hidden_states,     // [N, K_dim] BF16
    torch::Tensor logits,            // [N, E] FP32 pre-allocated (optional)
    torch::Tensor topk_indices,      // [N, topk] int32 pre-allocated (optional)
    torch::Tensor topk_weights,      // [N, topk] FP32 pre-allocated (optional)
    int64_t num_valid_tokens = -1
);

// Reduce: weighted scatter-add
// Input:  expert_output [max_disp, H] BF16, topk_pos [N*K] int32,
//         topk_weights [N, K] FP32
// Output: output [N, H] BF16
torch::Tensor reduce_weighted_scatter_cuda(
    torch::Tensor expert_output,
    torch::Tensor topk_pos,
    torch::Tensor topk_weights,
    int64_t N,
    int64_t H,
    int64_t K,
    torch::Tensor output,  // optional pre-allocated
    int64_t num_valid_tokens = -1  // -1 = process all N
);
