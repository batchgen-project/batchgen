# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                            #
# ---------------------------------------------------------------------------- #

"""GLM-5 specific planner for BatchGen configuration."""

import logging

import torch

from batchgen.contracts.parallel_declaration import (
    planned_resident_experts,
    replicated_prefill_world_ep_decode_layout,
)
from batchgen.planner.base_planner import BasePlanner


GLM5_NUM_ROUTED_EXPERTS = 256


def glm5_local_expert_split(ep_config, world_size: int) -> tuple:
    """(offloading enabled, routed experts a rank keeps resident in decode)."""
    return planned_resident_experts(ep_config, world_size, GLM5_NUM_ROUTED_EXPERTS)


def glm5_server_layout(engine_config, world_size: int):
    """GLM-5's layout, resolved before the model manager is built: every
    module replicated and streamed in prefill; in decode a resident attention
    per rank and the routed experts partitioned over the world."""
    _, resident = glm5_local_expert_split(engine_config.EP_Config, world_size)
    return replicated_prefill_world_ep_decode_layout(
        world_size,
        decode_moe_fully_resident=resident == GLM5_NUM_ROUTED_EXPERTS // int(world_size),
    )


class GLM5Planner(BasePlanner):
    """Planner specialized for GLM-5 models.

    Key differences from DeepSeek-V3:
    - 78 layers (vs 61)
    - hidden_size=6144 (vs 7168)
    - q_lora_rank=2048 (vs 1536)
    - qk_nope_head_dim=192, v_head_dim=256
    - 75 MoE layers (vs 60), expert size 36MB (vs ~40MB)
    """

    MAGIC_NUM = 672_000
    DEFAULT_MEM_FRAC = 0.85
    NUM_EXPERTS = 256

    # GLM-5 decode supports only the decoupled GPU path; this declaration
    # replaces the unconditional attn_mode force-write this class carried.
    FORCED_DECODE_MODE = 3

    # GLM-5 specific constants
    NUM_LAYERS = 78
    COMPRESSED_KV_DIM = 576  # kv_lora_rank(512) + qk_rope_head_dim(64)

    def __init__(self, model_name: str = ""):
        super().__init__()
        self.is_fp8 = "fp8" in model_name.lower()
        if self.is_fp8:
            self.EXPERT_SIZE_GB = 2.7   # 75 MoE layers * 36MB FP8
        else:
            self.EXPERT_SIZE_GB = 5.4   # 75 MoE layers * 72MB BF16

    def __version__(self):
        return "0.1.0"

    def _available_gpu_memory_gb(self) -> float:
        """Usable memory for the configured device: DEFAULT_MEM_FRAC of the
        queried total. A failed device query raises (FAIL FAST): planning
        against a guessed capacity silently mis-sizes every budget."""
        device = getattr(self.config.Basic_Config, "device_torch", None)
        if not torch.cuda.is_available():
            raise RuntimeError(
                "GLM5Planner cannot size the plan: torch.cuda.is_available() "
                "returned False, so torch.cuda.get_device_properties has no "
                "device to query"
            )
        if device is None:
            device = torch.cuda.current_device()
        try:
            total = torch.cuda.get_device_properties(device).total_memory
        except (AssertionError, RuntimeError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "GLM5Planner cannot size the plan: "
                f"torch.cuda.get_device_properties({device!r}) failed: {exc}"
            ) from exc
        return float(total) / (1024 ** 3) * self.DEFAULT_MEM_FRAC

    def _adjust_config_for_model(self):
        """GLM-5 specific config adjustments."""
        if self.is_fp8:
            # Pure-DP grouped prefill acquires every one of the 256 routed
            # experts for a layer at once. Two layers let the core-engine H2D
            # worker fill L+1 while L computes; the staggered per-member walk
            # (weight_replica_group.stagger_task_for_member) is what spreads
            # the replica pulls across the owners' egress; deeper rings
            # alone do not move the wall and only cost device memory.
            self.config.GPU_Buffer_Config.num_prefill_module_buffer[
                "routed_expert"
            ] = 2 * self.NUM_EXPERTS
            self.config.GPU_Buffer_Config.num_prefill_module_buffer[
                "shared_expert"
            ] = 2
            # Replica transport keeps two attention frames in flight.
            self.config.GPU_Buffer_Config.num_prefill_module_buffer["attn"] = 2
            # Device memory the prefill prefix pool leaves for the forward.
            # Measured on a pooled 64k-token-prefix wave (8xH200, 2026-11-03):
            # between the budget measurement and the chunk forward the prefill
            # expert ring and instance buffers grow allocations by ~19.5 GiB,
            # and the packed sparse-prefill forward (DSA top-k scoring against
            # a 64k context included) peaks ~21 GiB more — 40.5 GiB real
            # growth; the earlier provisional 24 GiB left the pool budget
            # overcommitted and a 64k wave died in fp8_mqa_logits with the
            # pool at its planned peak. 56 GiB = the measured growth plus
            # ~38% headroom for longer contexts and allocator fragmentation;
            # the executor still fails loudly if a chunk exceeds it.
            self.config.Module_Batching_Config.prefill_prefix_pool_workspace_bytes = (
                56 * 2**30
            )

    def _compute_batch_configs(self):
        """Compute batch sizes with GLM-5 specific constants.

        Overrides base class which hardcodes DeepSeek values:
        - 61 layers -> 78 layers for per-sequence KV size
        - 2.4 GB/expert -> 2.7 GB/expert for memory budgeting
        """
        kv_element_size = 2 if self.config.Basic_Config.kv_dtype == "bfloat16" else 1

        expert_per_rank = self.NUM_EXPERTS // self.world_size
        assert expert_per_rank > 0, "EXPERT_PER_RANK must be greater than 0"

        attn_decoding_micro_batch_size = self.MAGIC_NUM // self.max_prompt_length
        attn_decoding_micro_batch_size = 2 ** (attn_decoding_micro_batch_size.bit_length() - 1)

        num_k_buffer = 6
        k_buffer_size = (
            num_k_buffer * attn_decoding_micro_batch_size *
            self.max_context_length * self.COMPRESSED_KV_DIM / (1024 ** 3) * kv_element_size
        )
        self.config.GPU_Buffer_Config.kv_buffer_num_tokens = (
            attn_decoding_micro_batch_size * self.max_context_length
        )

        available_gpu_mem = self._available_gpu_memory_gb()
        model_skeleton_size = 6
        cuda_page_table_default_size = 5
        nccl_default_buffer_usage = 2.5

        non_static_memory_usage = k_buffer_size + model_skeleton_size + cuda_page_table_default_size
        available_memory_for_expert_cache = available_gpu_mem - non_static_memory_usage

        if self.config.EP_Config.enable_offloading and self.config.EP_Config.offloading_ratio > 0:
            num_local_expert_per_layer = int(expert_per_rank * (1 - self.config.EP_Config.offloading_ratio))
            num_offloaded = expert_per_rank - num_local_expert_per_layer
            num_decoding_module_buffer_routed_expert = num_offloaded + 2
            logging.info(
                f"EP offloading enabled: {num_local_expert_per_layer} persistent, "
                f"{num_offloaded} offloaded, {num_decoding_module_buffer_routed_expert} buffers"
            )
        else:
            num_local_expert_per_layer = min(
                expert_per_rank,
                int(available_memory_for_expert_cache // self.EXPERT_SIZE_GB)
            )
            num_decoding_module_buffer_routed_expert = expert_per_rank - num_local_expert_per_layer + 2

        if self.config.Basic_Config.attn_mode == 3:
            if not self.config.EP_Config.enable_offloading:
                num_local_expert_per_layer = expert_per_rank

            expert_size = num_local_expert_per_layer * self.EXPERT_SIZE_GB
            moe_decode_memory_budget = (
                available_gpu_mem
                - model_skeleton_size
                - cuda_page_table_default_size
                - expert_size
                - nccl_default_buffer_usage
            )
            if moe_decode_memory_budget <= 0:
                raise RuntimeError(
                    "GLM-5 attn_mode=3 requires all local MoE experts to be "
                    f"persistent, but world_size={self.world_size} requires "
                    f"{expert_per_rank} experts/rank and exceeds the planner "
                    f"memory budget by {-moe_decode_memory_budget:.2f} GB. "
                    "Use the validated two-node H20 configuration or an "
                    "explicit offloading plan."
                )
            per_seq_size = (
                self.max_context_length * self.NUM_LAYERS * self.COMPRESSED_KV_DIM
                / (1024 ** 3) * kv_element_size
            )
            self.config.Module_Batching_Config.MoE_decoding_micro_batch_size = int(
                moe_decode_memory_budget / per_seq_size
            )
            logging.info(
                f"Max Available MoE decoding micro batch size: "
                f"{self.config.Module_Batching_Config.MoE_decoding_micro_batch_size}"
            )

        if num_local_expert_per_layer == expert_per_rank and not self.config.EP_Config.enable_offloading:
            num_decoding_module_buffer_routed_expert = 0

        self.config.Module_Batching_Config.attn_decoding_micro_batch_size = attn_decoding_micro_batch_size
        self.config.GPU_Buffer_Config.num_k_buffer = num_k_buffer
        self.config.GPU_Buffer_Config.num_decoding_module_buffer["routed_expert"] = num_decoding_module_buffer_routed_expert
        self.config.EP_Config.num_local_expert_per_layer = num_local_expert_per_layer

        if self.config.Basic_Config.attn_mode == 3 and not self.config.EP_Config.enable_offloading:
            self.config.GPU_Buffer_Config.num_decoding_module_buffer["routed_expert"] = 0

    def get_module_shapes(self) -> dict:
        """Return GLM-5 specific tensor shapes."""
        return {
            "hidden_size": 6144,
            "num_attention_heads": 64,
            "num_kv_heads": 64,
            "num_layers": 78,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "expert_hidden_size": 2048,
            "kv_lora_rank": 512,
            "q_lora_rank": 2048,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
        }
