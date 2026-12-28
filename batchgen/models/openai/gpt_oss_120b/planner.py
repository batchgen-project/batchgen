# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                            #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
#  you may not use this file except in compliance with the license.             #
#                                                                               #
#  you may obtain a copy of the license at                                      #
#                                                                               #
#                  http://www.apache.org/licenses/license-2.0                   #
#                                                                               #
#  unless required by applicable law or agreed to in writing, software          #
#  distributed under the license is distributed on an "as is" basis,            #
#  without warranties or conditions of any kind, either express or implied.     #
#  see the license for the specific language governing permissions and          #
#  limitations under the license.                                               #
# ---------------------------------------------------------------------------- #

"""GPT-OSS-120B specific planner for BatchGen configuration.

Optimized for single H20 GPU deployment with MXFP4 quantized weights.
"""

from batchgen.planner.base_planner import BasePlanner


GPT_OSS_NUM_ROUTED_EXPERTS = 128


def gpt_oss_verify_token_capacity(padding_bsz: int, max_draft_k: int = 0) -> int:
    """Exact per-rank capacity for an anchor plus the configured draft suffix."""
    if type(padding_bsz) is not int or padding_bsz <= 0:
        raise ValueError("padding_bsz must be a positive integer")
    if type(max_draft_k) is not int or max_draft_k < 0:
        raise ValueError("max_draft_k must be a nonnegative integer")
    return padding_bsz * (max_draft_k + 1)


def gpt_oss_local_expert_split(
    ep_config, world_size: int, num_local_experts: int,
    num_routed_experts: int = GPT_OSS_NUM_ROUTED_EXPERTS,
) -> tuple:
    """(EP offloading on, experts resident per layer, experts owned per layer).

    A deployment constant: derived from the world size and the EP
    configuration only, so the layout and the strategy manager read this one
    answer. A single-GPU deployment decodes with every expert resident.
    """
    if world_size <= 1:
        owned = int(num_local_experts)
        return False, owned, owned
    owned = int(num_routed_experts) // int(world_size)
    if world_size > 8:
        return False, owned, owned
    if ep_config.enable_offloading:
        return True, int(owned * (1 - ep_config.offloading_ratio)), owned
    return False, owned, owned


def gpt_oss_server_layout(engine_config, world_size: int, num_local_experts: int):
    """GPT-OSS's layout, resolved before the model manager is built: prefill
    streams the attention weights and replicates every routed expert per rank
    (resident unless EP offloading streams them); decode keeps attention
    resident per rank and partitions the experts over the world."""
    from batchgen.contracts.parallel_declaration import replicated_prefill_world_ep_decode_layout

    ep_config = engine_config.EP_Config
    _, resident, owned = gpt_oss_local_expert_split(ep_config, world_size, num_local_experts)
    return replicated_prefill_world_ep_decode_layout(
        world_size,
        decode_moe_fully_resident=resident >= owned,
        prefill_moe_residency="streamed" if ep_config.enable_offloading else "resident",
    )


class GptOssPlanner(BasePlanner):
    """Planner specialized for GPT-OSS-120B model.

    Optimized for single H20 GPU (96GB) with MXFP4 quantization.

    Model characteristics:
    - 117B parameters (5.1B active)
    - 36 layers, hidden_size=2880
    - GQA: 64 heads, 8 KV heads
    - 128 experts, Top-4 routing
    - MXFP4 quantization (~55GB weights)
    """

    # Model-specific constants
    MAGIC_NUM = 90_000  # Optimized for GPT-OSS MoE architecture
    DEFAULT_MEM_FRAC = 0.90  # Higher utilization for single GPU
    NUM_EXPERTS = 128  # Total experts in GPT-OSS-120B
    NUM_LAYERS = 36

    def __version__(self):
        """Version for H20 single GPU and GPT-OSS-120B."""
        return "0.1.0"

    def _adjust_config_for_model(self):
        """GPT-OSS-specific config adjustments.

        For single H20 GPU (world_size == 1):
        - All 128 experts local (no expert parallelism needed)
        - Expert indices computed dynamically in model based on rank/world_size
        - MXFP4 experts are smaller than FP8 (~0.4GB vs 2.4GB each)

        For world_size == 1:
        - experts_per_rank = NUM_EXPERTS // 1 = 128
        - routed_expert_start_idx = 0 * 128 = 0
        - routed_expert_end_idx = 1 * 128 = 128

        GPT-OSS specific settings:
        - No shared experts (set buffer counts to 0)
        """
        # Override base planner's num_local_expert calculation
        # Base planner assumes 2.4GB per expert (FP8), but MXFP4 experts are ~0.4GB
        # For world_size == 1, all experts should be local
        if self.world_size == 1:
            # All 128 experts fit on single H20 with MXFP4 (~55GB total)
            self.config.EP_Config.num_local_expert_per_layer = self.NUM_EXPERTS
            # No module buffer swapping needed - all experts resident
            self.config.GPU_Buffer_Config.num_decoding_module_buffer["routed_expert"] = 0

        # GPT-OSS does NOT have shared experts - no decode slots (the prefill
        # ring is planned by _prefill_streamed_modules_per_layer).
        self.config.GPU_Buffer_Config.num_decoding_module_buffer["shared_expert"] = 0

        # In-wave prefix pool: the prefill HBM budget the pool planner may
        # use for pooled chunks. Sized from the measured allocation peak of
        # the largest supported pool chunk plus allocator reservation slack;
        # the worker fails loudly if a chunk's allocated peak passes this
        # value, so an undersized budget cannot corrupt a wave.
        self.config.Module_Batching_Config.prefill_prefix_pool_workspace_bytes = 16 * 2**30

    def _prefill_streamed_modules_per_layer(self) -> dict:
        """Prefill streams one attention per layer; the routed experts are
        resident (zero ring slots) unless EP offloading streams every one of
        them (the PSM's prefill copy task lists all of a layer's experts
        exactly when ``EP_Config.enable_offloading``); no shared expert."""
        streamed_experts = (
            self.NUM_EXPERTS if self.config.EP_Config.enable_offloading else 0
        )
        return {"attn": 1, "routed_expert": streamed_experts, "shared_expert": 0}

    def get_module_shapes(self) -> dict:
        """Return GPT-OSS-120B specific tensor shapes."""
        return {
            "hidden_size": 2880,
            "num_attention_heads": 64,
            "num_kv_heads": 8,  # GQA 8:1 ratio
            "head_dim": 64,
            "num_layers": 36,
            "num_experts": 128,
            "num_experts_per_tok": 4,  # Top-4 experts selected
            "expert_intermediate_size": 2880,  # SwiGLU intermediate
            "sliding_window": 128,  # For alternating attention
            "vocab_size": 201088,
            # MXFP4 specific
            "mxfp4_block_size": 32,  # FP4 values per scale
        }

    def get_memory_estimate(self) -> dict:
        """Estimate memory usage for GPT-OSS-120B on H20.

        Returns dict with memory estimates in GB.
        """
        return {
            "moe_weights_mxfp4": 55.0,  # 128 experts, MXFP4 quantized
            "attention_weights_bf16": 3.0,  # GQA attention (not quantized)
            "embeddings_lm_head": 2.0,  # Embeddings + LM head (not quantized)
            "kv_cache_32k_batch16": 3.0,  # KV cache estimate
            "activations_workspace": 8.0,  # Runtime buffers
            "total_estimate": 71.0,
            "h20_total": 96.0,
            "headroom": 25.0,
        }


# Alias for backward compatibility
Scheduler = GptOssPlanner
