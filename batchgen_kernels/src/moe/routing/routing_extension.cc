/*
 * GPT-OSS-120B MoE Routing CUDA Extension.
 *
 * PyTorch C++ extension binding for CUDA routing kernels.
 * Built via torch.utils.cpp_extension.load() JIT compilation.
 */

#include <torch/python.h>
#include "routing_ops.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gate_topk_softmax", &gate_topk_softmax_cuda,
          "Gate: fused top-k selection + softmax (CUDA)",
          py::arg("router_logits"),
          py::arg("k"),
          py::arg("topk_indices"),
          py::arg("topk_weights"),
          py::arg("num_valid_tokens") = -1);

    m.def("dispatch_count_gather", &dispatch_count_gather_cuda,
          "Dispatch: count+prefix_sum + gather (CUDA, 2 fused kernels)",
          py::arg("x"),
          py::arg("topk_indices"),
          py::arg("expert_start"),
          py::arg("num_local_experts"),
          py::arg("expert_counts"),
          py::arg("expert_offsets"),
          py::arg("expert_counters"),
          py::arg("dispatched_x"),
          py::arg("topk_pos"),
          py::arg("num_valid_tokens") = -1);

    // Bound through a lambda so the trailing arguments are genuine Python
    // optionals: a `py::arg` default of `torch::Tensor()` still displays a
    // default but the CUDA 13 build rejects the six-argument call. `c10::nullopt`
    // forwards the undefined tensor the CUDA implementation already reads as
    // "all rows valid" / "no latent epilogue", matching the attention bindings,
    // so the legacy K2.5/GLM six-argument call keeps working unchanged.
    m.def("gate_sigmoid_topk",
          [](torch::Tensor router_logits,
             torch::Tensor e_score_correction,
             int k,
             float routed_scaling_factor,
             torch::Tensor topk_indices,
             torch::Tensor topk_weights,
             c10::optional<torch::Tensor> num_valid_tokens,
             c10::optional<torch::Tensor> latent_out,
             c10::optional<int64_t> latent_offset,
             c10::optional<torch::Tensor> rank_token_counts,
             c10::optional<int64_t> rows_per_rank) {
              return gate_sigmoid_topk_cuda(
                  router_logits, e_score_correction, k, routed_scaling_factor,
                  topk_indices, topk_weights,
                  num_valid_tokens.value_or(torch::Tensor()),
                  latent_out.value_or(torch::Tensor()),
                  // 0 can never be a valid offset (it would overlap the router
                  // columns), so an omitted offset fails closed in the CUDA
                  // implementation rather than reading the wrong columns.
                  latent_offset.value_or(0),
                  rank_token_counts.value_or(torch::Tensor()),
                  // 0 rows per rank is rejected whenever the counts are given,
                  // so an omitted value cannot pass as a real block size.
                  rows_per_rank.value_or(0));
          },
          "Gate: fused sigmoid + top-k + normalize + scale (CUDA, K2.5/K3)",
          py::arg("router_logits"),
          py::arg("e_score_correction"),
          py::arg("k"),
          py::arg("routed_scaling_factor"),
          py::arg("topk_indices"),
          py::arg("topk_weights"),
          py::arg("num_valid_tokens") = c10::nullopt,
          py::arg("latent_out") = c10::nullopt,
          py::arg("latent_offset") = c10::nullopt,
          py::arg("rank_token_counts") = c10::nullopt,
          py::arg("rows_per_rank") = c10::nullopt);

    m.def("gate_sigmoid_topk_warp",
          [](torch::Tensor router_logits,
             torch::Tensor e_score_correction,
             int k,
             float routed_scaling_factor,
             torch::Tensor topk_indices,
             torch::Tensor topk_weights,
             c10::optional<torch::Tensor> num_valid_tokens,
             c10::optional<torch::Tensor> rank_token_counts,
             c10::optional<int64_t> rows_per_rank) {
              return gate_sigmoid_topk_warp_cuda(
                  router_logits, e_score_correction, k, routed_scaling_factor,
                  topk_indices, topk_weights,
                  num_valid_tokens.value_or(torch::Tensor()),
                  rank_token_counts.value_or(torch::Tensor()),
                  rows_per_rank.value_or(0));
          },
          "Gate, one warp per token (E <= 256): byte-identical to gate_sigmoid_topk, "
          "int32 or int64 ids (CUDA)",
          py::arg("router_logits"),
          py::arg("e_score_correction"),
          py::arg("k"),
          py::arg("routed_scaling_factor"),
          py::arg("topk_indices"),
          py::arg("topk_weights"),
          py::arg("num_valid_tokens") = c10::nullopt,
          py::arg("rank_token_counts") = c10::nullopt,
          py::arg("rows_per_rank") = c10::nullopt);

    m.def("gate_sigmoid_topk_mxfp8_bf16",
          [](torch::Tensor router_logits_bf16,
             torch::Tensor e_score_correction,
             int k,
             float routed_scaling_factor,
             torch::Tensor topk_indices,
             torch::Tensor topk_weights,
             c10::optional<torch::Tensor> num_valid_tokens,
             torch::Tensor latent_q_out,
             torch::Tensor latent_sf_out,
             int64_t latent_offset,
             c10::optional<torch::Tensor> latent_gathered_bf16) {
              return gate_sigmoid_topk_mxfp8_bf16_cuda(
                  router_logits_bf16, e_score_correction, k, routed_scaling_factor,
                  topk_indices, topk_weights,
                  num_valid_tokens.value_or(torch::Tensor()),
                  latent_q_out, latent_sf_out, latent_offset,
                  latent_gathered_bf16.value_or(torch::Tensor()));
          },
          "Fused BF16 sigmoid top-k routing + vectorized MXFP8 latent quant (PDL)",
          py::arg("router_logits_bf16"),
          py::arg("e_score_correction"),
          py::arg("k"),
          py::arg("routed_scaling_factor"),
          py::arg("topk_indices"),
          py::arg("topk_weights"),
          py::arg("num_valid_tokens") = c10::nullopt,
          py::arg("latent_q_out"),
          py::arg("latent_sf_out"),
          py::arg("latent_offset"),
          py::arg("latent_gathered_bf16") = c10::nullopt);

    m.def("gate_sigmoid_topk_bf16_bitonic",
          [](torch::Tensor router_logits_bf16,
             torch::Tensor e_score_correction,
             int k,
             float routed_scaling_factor,
             torch::Tensor topk_indices,
             torch::Tensor topk_weights,
             c10::optional<torch::Tensor> num_valid_tokens) {
              return gate_sigmoid_topk_bf16_bitonic_cuda(
                  router_logits_bf16, e_score_correction, k, routed_scaling_factor,
                  topk_indices, topk_weights,
                  num_valid_tokens.value_or(torch::Tensor()));
          },
          "Decoupled uint64 bitonic-merge BF16 sigmoid top-16 router (PDL)",
          py::arg("router_logits_bf16"),
          py::arg("e_score_correction"),
          py::arg("k"),
          py::arg("routed_scaling_factor"),
          py::arg("topk_indices"),
          py::arg("topk_weights"),
          py::arg("num_valid_tokens") = c10::nullopt);

    m.def("mxfp8_quant_gathered_bf16",
          [](torch::Tensor latent_gathered_bf16,
             c10::optional<torch::Tensor> num_valid_tokens,
             torch::Tensor latent_q_out,
             torch::Tensor latent_sf_out) {
              mxfp8_quant_gathered_bf16_cuda(
                  latent_gathered_bf16,
                  num_valid_tokens.value_or(torch::Tensor()),
                  latent_q_out,
                  latent_sf_out);
          },
          "Multi-CTA rank-major gathered BF16 -> MXFP8 + UE8M0 quantizer (PDL)",
          py::arg("latent_gathered_bf16"),
          py::arg("num_valid_tokens") = c10::nullopt,
          py::arg("latent_q_out"),
          py::arg("latent_sf_out"));

    m.def("fused_rmsnorm_up_proj_add",
          &fused_rmsnorm_up_proj_add_cuda,
          "Fused RMSNorm + rank-slice + row-sharded up_proj + shared_add (M in {1, 2}, PDL)",
          py::arg("routed_full"),
          py::arg("norm_weight"),
          py::arg("up_weight"),
          py::arg("shared_out"),
          py::arg("out"),
          py::arg("eps"),
          py::arg("lo"));

    m.def("build_trtllm_moe_routing_metadata_pdl", &build_trtllm_moe_routing_metadata_pdl_cuda,
          "Build TRT-LLM MoE routing metadata from unpacked top-k routes (PDL)");

    m.def("extract_strided_bf16_pdl", &extract_strided_bf16_pdl_cuda,
          "128-bit PDL strided BF16 slice extract");

    m.def("rmsnorm_slice_pdl",
          &rmsnorm_slice_pdl_cuda,
          "PDL RMSNorm writing only the contiguous rank slice [lo : lo + cols)",
          py::arg("x"),
          py::arg("weight"),
          py::arg("out"),
          py::arg("eps"),
          py::arg("lo"));

    m.def("situ_and_mul_pdl",
          &situ_and_mul_pdl_cuda,
          "PDL BF16 SiTU-and-multiply ([M, 2*d] -> [M, d])",
          py::arg("x"),
          py::arg("out"),
          py::arg("beta"),
          py::arg("has_linear_beta"),
          py::arg("linear_beta"));

    m.def("fused_sigmoid_mul_pdl",
          &fused_sigmoid_mul_pdl_cuda,
          "PDL BF16 x * sigmoid(gate) -> out",
          py::arg("x"),
          py::arg("gate"),
          py::arg("out"));

    m.def("sampling_div_argmax_cuda", &sampling_div_argmax_cuda,
          "Exact FP32 division and row argmax without an intermediate tensor",
          py::arg("probs"), py::arg("q"));

    m.def("sampling_validate_and_mask",
          &sampling_validate_and_mask_cuda,
          "Single-pass sampling probs validation + in-place bad-row mask",
          py::arg("probs"));

    m.def("sampling_splitv_softmax_validate",
          &sampling_splitv_softmax_validate_cuda,
          "Split-V 2-pass PDL fused argmax + temp-scale + softmax + validate/mask",
          py::arg("logits"),
          py::arg("temps"));

    m.def("sampling_splitv_softmax_draw",
          &sampling_splitv_softmax_draw_cuda,
          "Vectorized Split-V PDL fused softmax + validate + exponential-race draw",
          py::arg("logits"),
          py::arg("temps"),
          py::arg("q"));

    m.def("assemble_gathered_logits_bf16",
          &assemble_gathered_logits_bf16_cuda,
          "Coalesced 128-bit PDL [G, B, C] -> [B, G*C] gathered BF16 logits transpose",
          py::arg("gathered"));

    m.def("router_bias_cast", &router_bias_cast_cuda,
          "Router epilogue: fused BF16 bias add + BF16->FP32 cast (CUDA)",
          py::arg("logits"),
          py::arg("bias"),
          py::arg("output"));

    m.def("glm5_router_gemm", &glm5_router_gemm_cuda,
          "GLM-5 router GEMM: BF16 hidden x BF16 weight^T -> FP32 logits (CUDA)",
          py::arg("hidden_states"),
          py::arg("router_weight"),
          py::arg("rank_token_counts"),
          py::arg("output"),
          py::arg("bucket_size"),
          py::arg("world_size"));

    // The WGMMA fused gate (create/destroy/warmup/forward) is bound by its
    // own extension, _C_routing_wgmma (fused_gate_extension.cc), so this
    // generic routing module links on every supported architecture.

    m.def("reduce_weighted_scatter", &reduce_weighted_scatter_cuda,
          "Reduce: weighted scatter-add (CUDA)",
          py::arg("expert_output"),
          py::arg("topk_pos"),
          py::arg("topk_weights"),
          py::arg("N"),
          py::arg("H"),
          py::arg("K"),
          py::arg("output"),
          py::arg("num_valid_tokens") = -1);
}
