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

"""Base planner class for model-specific configuration planning.

All behaviors controlled by config flags. Worker reads from config,
never uses hardcoded values.
"""

from abc import ABC, abstractmethod
import logging
from typing import Dict, Mapping, Optional, Tuple

from batchgen.config.config import EngineConfig
from batchgen.config.decode_strategy import apply_normalized_attn_mode


#: Layers of this GPU's streamed modules every prefill weight ring holds by
#: default, for every model and every streamed module type: one layer is
#: consumed while the copy engine fills the next, so the host-to-device stream
#: never waits on a ring slot the consumer still holds.
PREFILL_RING_LAYERS = 2

#: The module type whose instances per layer scale with the expert count.
ROUTED_EXPERT = "routed_expert"


def two_layer_prefill_ring(streamed_per_layer: Mapping[str, int]) -> Dict[str, int]:
    """Ring slots per module type: ``PREFILL_RING_LAYERS`` layers of the
    instances of that type this GPU streams in one prefill layer.

    ``streamed_per_layer`` maps every module type the engine knows to the
    number of its instances this GPU streams per layer: 1 for a streamed
    attention or shared expert, the GPU's local routed-expert count for the
    routed experts (e.g. ``num_experts // ep_size`` under ``ep8:streamed``),
    and 0 for a resident type, which never touches the ring.
    """
    ring = {}
    for module_type, count in streamed_per_layer.items():
        count = int(count)
        if count < 0:
            raise ValueError(
                f"{module_type}: streamed instances per layer must be "
                f"non-negative, got {count}"
            )
        ring[module_type] = PREFILL_RING_LAYERS * count
    return ring


def prefill_ring_bytes(ring: Mapping[str, int], slot_bytes: Mapping[str, int]) -> int:
    """Exact device bytes of ``ring`` (slots x bytes of one slot)."""
    missing = sorted(m for m, slots in ring.items() if slots and m not in slot_bytes)
    if missing:
        raise ValueError(f"no slot size for streamed module types {missing}")
    for module, slots in ring.items():
        if slots and int(slot_bytes[module]) <= 0:
            raise ValueError(f"{module}: slot size must be positive")
    return sum(int(slots) * int(slot_bytes[m]) for m, slots in ring.items() if slots)


def fit_prefill_ring_to_hbm(
    *,
    model: str,
    streamed_per_layer: Mapping[str, int],
    slot_bytes: Mapping[str, int],
    available_bytes: int,
) -> Dict[str, int]:
    """The two-layer ring, shrunk only when exact accounting proves it
    cannot fit in ``available_bytes``.

    ``slot_bytes`` (bytes of one slot per streamed type) and
    ``available_bytes`` (device bytes the ring may take after every other
    planned consumer) must come from exact accounting; a caller without such
    inputs keeps the two-layer ring instead of calling this.

    Degradation order when two layers do not fit: the non-routed streamed
    types keep two layers only if one whole layer of routed experts still
    fits beside them, else one layer; the routed experts then take every
    whole slot that remains, up to two layers. A plan that cannot hold one
    slot of every streamed type raises. Every shrink is logged as a warning
    with the budget, the need and the degraded slot counts — never silent.
    """
    ring = two_layer_prefill_ring(streamed_per_layer)
    available_bytes = int(available_bytes)
    need = prefill_ring_bytes(ring, slot_bytes)
    if need <= available_bytes:
        return ring

    routed_per_layer = int(streamed_per_layer.get(ROUTED_EXPERT, 0))
    routed_slot = int(slot_bytes[ROUTED_EXPERT]) if routed_per_layer else 0
    non_routed = {
        m: int(n) for m, n in streamed_per_layer.items()
        if m != ROUTED_EXPERT and int(n) > 0
    }

    def non_routed_bytes(layers: int) -> int:
        return sum(layers * n * int(slot_bytes[m]) for m, n in non_routed.items())

    layers = (
        PREFILL_RING_LAYERS
        if non_routed_bytes(PREFILL_RING_LAYERS) + routed_per_layer * routed_slot
        <= available_bytes
        else 1
    )
    degraded = {m: 0 for m in ring}
    for m, n in non_routed.items():
        degraded[m] = layers * n
    left = available_bytes - non_routed_bytes(layers)
    if routed_per_layer:
        degraded[ROUTED_EXPERT] = (
            min(ring[ROUTED_EXPERT], left // routed_slot) if left > 0 else 0
        )
    if left < 0 or (routed_per_layer and degraded[ROUTED_EXPERT] < 1):
        raise RuntimeError(
            f"{model}: the prefill weight ring cannot hold one slot of every "
            f"streamed module type: {available_bytes} B available, "
            f"{non_routed_bytes(1) + routed_slot} B needed for one slot each "
            f"(two-layer ring {ring} would need {need} B)"
        )
    logging.warning(
        "[PREFILL-RING] %s: the two-layer prefill ring %s needs %d B "
        "(%.3f GiB) but exact HBM accounting leaves %d B (%.3f GiB); "
        "degraded to %s = %d B (routed experts %d of %d slots, %.2f layers)",
        model, ring, need, need / 2**30, available_bytes,
        available_bytes / 2**30, degraded,
        prefill_ring_bytes(degraded, slot_bytes),
        degraded.get(ROUTED_EXPERT, 0), ring.get(ROUTED_EXPERT, 0),
        (degraded.get(ROUTED_EXPERT, 0) / routed_per_layer
         if routed_per_layer else float(layers)),
    )
    return degraded


class BasePlanner(ABC):
    """Base class for model-specific planners.

    Planners decide config values, workers execute based on those configs.
    This separation ensures all worker behaviors are controlled by flags.
    """

    # Subclasses MUST override these class attributes
    MAGIC_NUM: int = NotImplemented
    DEFAULT_MEM_FRAC: float = NotImplemented
    NUM_EXPERTS: int = NotImplemented

    # A model family that supports only one decode path declares it here;
    # apply_normalized_attn_mode applies it after validating the raw code.
    FORCED_DECODE_MODE: int | None = None

    def __init__(self):
        """Initialize planner. Config parameters set via generate_config()."""
        pass

    # Generate all sections from the basic config populated by the initializer.
    def generate_config(self, config: EngineConfig, model_type: str | None) -> EngineConfig:
        apply_normalized_attn_mode(config.Basic_Config, model_type, self.FORCED_DECODE_MODE)
        self.model_type = model_type
        self.config = config
        self.max_prompt_length = config.Basic_Config.padding_length
        self.max_response_length = config.Basic_Config.max_decoding_length
        self.max_context_length = self.max_prompt_length + self.max_response_length
        self.world_size = config.Basic_Config.world_size

        # Set default configs (common + model-specific)
        self._set_default_configs()

        # Compute batch sizes and buffer configs
        self._compute_batch_configs()

        # Model-specific adjustments
        self._adjust_config_for_model()

        # Prefill weight rings last: they read the resolved prefill layout.
        self._plan_prefill_rings()

        return self.config

    def _prefill_streamed_modules_per_layer(self) -> Dict[str, int]:
        """Instances of each module type this GPU streams per prefill layer.

        Default: the replicated streamed prefill every BasePlanner family
        declares (``replicated_prefill_world_ep_decode_layout``): each GPU
        streams one attention, one shared expert and EVERY routed expert of
        each layer it computes. A family with another prefill layout (a
        resident type, an expert partition) overrides this.
        """
        return {
            "attn": 1,
            ROUTED_EXPERT: int(self.NUM_EXPERTS),
            "shared_expert": 1,
        }

    def _prefill_ring_hbm_accounting(
        self, streamed_per_layer: Mapping[str, int],
    ) -> Optional[Tuple[Dict[str, int], int]]:
        """``(slot_bytes, available_bytes)`` from exact HBM accounting, or
        None when this plan has no exact inputs (the two-layer ring is then
        kept and the engine's ring allocation is the check)."""
        return None

    def _plan_prefill_rings(self):
        """Two layers of this GPU's streamed modules for every ring type,
        shrunk only when exact HBM accounting proves two layers cannot fit."""
        streamed = self._prefill_streamed_modules_per_layer()
        model = type(self).__name__
        accounting = self._prefill_ring_hbm_accounting(streamed)
        if accounting is None:
            ring = two_layer_prefill_ring(streamed)
            logging.info(
                "[PREFILL-RING] %s: two-layer prefill ring %s (streamed per "
                "layer %s); this plan has no exact HBM accounting inputs, so "
                "the engine's ring allocation is the fit check",
                model, ring, dict(streamed),
            )
        else:
            slot_bytes, available_bytes = accounting
            ring = fit_prefill_ring_to_hbm(
                model=model,
                streamed_per_layer=streamed,
                slot_bytes=slot_bytes,
                available_bytes=available_bytes,
            )
            logging.info(
                "[PREFILL-RING] %s: prefill ring %s = %d B against %d B of "
                "exactly accounted HBM",
                model, ring, prefill_ring_bytes(ring, slot_bytes),
                int(available_bytes),
            )
        self.config.GPU_Buffer_Config.num_prefill_module_buffer = ring

    def _set_default_configs(self):
        """Set common default configs. Subclasses can override."""
        # Token-based prefill (for prepack mode, always recommended)
        self.config.Module_Batching_Config.prefill_micro_batch_token_cap = 131_072
        self.config.Module_Batching_Config.prepack_row_capacity = None

        # Sequence-based prefill (for non-prepack mode)
        self.config.Module_Batching_Config.attn_prefill_micro_batch_size = 8
        self.config.Module_Batching_Config.MoE_prefill_micro_batch_size = 8
        self.config.Module_Batching_Config.expert_prefill_batch_size_upper_bound = 4096

        self.config.Module_Batching_Config.attn_decoding_micro_batch_size = None
        self.config.Module_Batching_Config.MoE_decoding_micro_batch_size = None
        self.config.Module_Batching_Config.expert_decoding_batch_size_upper_bound = 2048

        # Default GPU Buffer Config. The prefill rings are planned last
        # (_plan_prefill_rings: two layers of this GPU's streamed modules),
        # once the model's prefill layout is resolved; nothing reads them
        # before that.
        self.config.GPU_Buffer_Config.num_prefill_module_buffer = {}
        self.config.GPU_Buffer_Config.num_decoding_module_buffer = {
            "attn": 1,
            "routed_expert": None,  # Set later based on available memory
            "shared_expert": 1
        }
        self.config.GPU_Buffer_Config.num_k_buffer = None
        self.config.GPU_Buffer_Config.num_v_buffer = 0

        # Default EP Config
        self.config.EP_Config.enable = True
        self.config.EP_Config.num_local_expert_per_layer = None

    def _compute_batch_configs(self):
        """Compute batch sizes based on model-specific constants."""
        kv_element_size = 2 if self.config.Basic_Config.kv_dtype == "bfloat16" else 1
        kv_token_bytes = (
            self.config.Host_Paged_KV_Config.bytes_per_token or 576 * kv_element_size
        )

        expert_per_rank = self.NUM_EXPERTS // self.world_size
        assert expert_per_rank > 0, "EXPERT_PER_RANK must be greater than 0"

        # Compute decoding micro batch size using model-specific MAGIC_NUM
        attn_decoding_micro_batch_size = self.MAGIC_NUM // self.max_prompt_length
        # Round down to nearest power of 2
        attn_decoding_micro_batch_size = 2 ** (attn_decoding_micro_batch_size.bit_length() - 1)

        num_k_buffer = 6
        k_buffer_size = (
            num_k_buffer * attn_decoding_micro_batch_size *
            self.max_context_length * kv_token_bytes / (1024 ** 3)
        )
        self.config.GPU_Buffer_Config.kv_buffer_num_tokens = (
            attn_decoding_micro_batch_size * self.max_context_length
        )

        # Memory calculations (assuming 96GB GPU)
        available_gpu_mem = 96 * self.DEFAULT_MEM_FRAC
        model_skeleton_size = 6
        cuda_page_table_default_size = 5
        nccl_default_buffer_usage = 2.5

        non_static_memory_usage = k_buffer_size + model_skeleton_size + cuda_page_table_default_size
        available_memory_for_expert_cache = available_gpu_mem - non_static_memory_usage

        # Check if EP offloading is enabled - if so, use offloading_ratio instead of memory-based calculation
        if self.config.EP_Config.enable_offloading and self.config.EP_Config.offloading_ratio > 0:
            # EP offloading: use offloading_ratio to determine persistent vs offloaded experts
            num_local_expert_per_layer = int(expert_per_rank * (1 - self.config.EP_Config.offloading_ratio))
            # Buffer count = number of offloaded experts + overhead
            num_offloaded = expert_per_rank - num_local_expert_per_layer
            num_decoding_module_buffer_routed_expert = num_offloaded + 2
            logging.info(
                f"EP offloading enabled: {num_local_expert_per_layer} persistent, "
                f"{num_offloaded} offloaded, {num_decoding_module_buffer_routed_expert} buffers"
            )
        else:
            # Default: calculate based on available GPU memory
            num_local_expert_per_layer = min(
                expert_per_rank,
                int(available_memory_for_expert_cache // 2.4)
            )
            num_decoding_module_buffer_routed_expert = expert_per_rank - num_local_expert_per_layer + 2

        if self.config.Basic_Config.attn_mode == 3:
            # For attn_mode=3 (dual-node or EP offloading), calculate MoE decoding batch size
            if not self.config.EP_Config.enable_offloading:
                # Dual-node mode: all experts persistent on GPU
                num_local_expert_per_layer = expert_per_rank
            # EP offloading mode: keep num_local_expert_per_layer from offloading calculation above

            expert_size = num_local_expert_per_layer * 2.4
            per_seq_size = self.max_context_length * 61 * kv_token_bytes / (1024 ** 3)
            self.config.Module_Batching_Config.MoE_decoding_micro_batch_size = int(
                (available_gpu_mem - model_skeleton_size - cuda_page_table_default_size -
                 expert_size - nccl_default_buffer_usage) / per_seq_size
            )
            logging.info(
                f"Max Available MoE decoding micro batch size: "
                f"{self.config.Module_Batching_Config.MoE_decoding_micro_batch_size}"
            )

        # Only zero out buffers if ALL experts are persistent (no offloading)
        if num_local_expert_per_layer == expert_per_rank and not self.config.EP_Config.enable_offloading:
            num_decoding_module_buffer_routed_expert = 0

        # Update config
        self.config.Module_Batching_Config.attn_decoding_micro_batch_size = attn_decoding_micro_batch_size
        self.config.GPU_Buffer_Config.num_k_buffer = num_k_buffer
        self.config.GPU_Buffer_Config.num_decoding_module_buffer["routed_expert"] = num_decoding_module_buffer_routed_expert
        self.config.EP_Config.num_local_expert_per_layer = num_local_expert_per_layer

        if self.config.Basic_Config.attn_mode == 3 and not self.config.EP_Config.enable_offloading:
            # Decoding module buffers are zero for dual-node mode (all experts persistent)
            # Note: For EP with offloading on single-node, we need to keep expert buffers
            self.config.GPU_Buffer_Config.num_decoding_module_buffer["routed_expert"] = 0
            self.config.GPU_Buffer_Config.num_decoding_module_buffer["attn"] = 0
            self.config.GPU_Buffer_Config.num_decoding_module_buffer["shared_expert"] = 0
            self.config.GPU_Buffer_Config.num_k_buffer = 0
            self.config.GPU_Buffer_Config.kv_buffer_num_tokens = 0
        elif self.config.EP_Config.enable_offloading:
            # EP with offloading: keep expert buffers, but zero out attn/shared_expert
            # (attention and shared experts are persistent in this mode)
            self.config.GPU_Buffer_Config.num_decoding_module_buffer["attn"] = 0
            self.config.GPU_Buffer_Config.num_decoding_module_buffer["shared_expert"] = 0
            logging.info(
                f"EP offloading mode: keeping {num_decoding_module_buffer_routed_expert} expert buffers, "
                f"attn and shared_expert buffers set to 0 (persistent)"
            )

        # Adjust prefill batch sizes based on prompt length
        if self.max_prompt_length > 14000:
            factor = self.max_prompt_length / 14000
            self.config.Module_Batching_Config.attn_prefill_micro_batch_size = int(
                self.config.Module_Batching_Config.attn_prefill_micro_batch_size / factor
            )
            self.config.Module_Batching_Config.MoE_prefill_micro_batch_size = int(
                self.config.Module_Batching_Config.MoE_prefill_micro_batch_size / factor
            )
        else:
            factor = self.max_prompt_length / 14000
            self.config.Module_Batching_Config.attn_prefill_micro_batch_size = min(
                32,
                int(self.config.Module_Batching_Config.attn_prefill_micro_batch_size / factor)
            )
            self.config.Module_Batching_Config.MoE_prefill_micro_batch_size = min(
                32,
                int(self.config.Module_Batching_Config.MoE_prefill_micro_batch_size / factor)
            )

    @abstractmethod
    def _adjust_config_for_model(self):
        """Subclasses implement model-specific config adjustments."""
        pass

    @abstractmethod
    def get_module_shapes(self) -> dict:
        """Return model-specific tensor shapes for GPU buffers."""
        pass
