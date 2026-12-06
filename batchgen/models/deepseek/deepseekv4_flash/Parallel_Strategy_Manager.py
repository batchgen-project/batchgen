# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                            #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
#  you may not use this file except in compliance with the license.             #
# ---------------------------------------------------------------------------- #

"""DeepSeek-V4-Flash parallel strategy manager.

This manager is V4-native and self-contained.  It instantiates the V4 model
surface, loads skeleton tensors by remapping BatchGen attribute names to V4
checkpoint names, and attaches local V4 wrappers for DP attention + EP MoE.
"""

from __future__ import annotations

import logging
import time

import torch

from batchgen.phase_lifecycle import (
    AdmitContext,
    ExitMode,
    PhaseEnterContext,
    PhaseKey,
)
from .model import DeepSeekV4FlashForCausalLM
from .tensor_contract import build_v4_weight_contract, model_key_to_checkpoint_key
from .wrappers import DeepSeekV4FlashAttnWrapper, DeepSeekV4FlashExpertWrapper
from batchgen.parallel_declaration import replicated_prefill_world_ep_decode


class DeepSeekV4FlashParallelStrategyManager:

    # The layouts this family implements (batchgen.parallel_declaration); a
    # resolved layout outside this table is refused at start-up by name.
    SUPPORTED_LAYOUTS = replicated_prefill_world_ep_decode(
        decode_attention=("streamed",),
        decode_moe=("streamed",),
    )
    def __init__(
        self,
        loaded_model_config,
        engine_config,
        model_config,
        core_engine,
        skeleton_state_dict,
        local_rank,
        global_rank,
        world_size,
    ):
        self.loaded_model_config = loaded_model_config
        self.engine_config = engine_config
        self.model_config = model_config
        self.core_engine = core_engine
        self.skeleton_state_dict = skeleton_state_dict
        self.local_rank = local_rank
        self.global_rank = global_rank
        self.world_size = world_size
        self.rank = global_rank
        self.state_dict_name_map, self.weight_copy_task = build_v4_weight_contract(
            model_config
        )

    def parallel_declaration(self, decode_graph_state=None):
        """DeepSeek-V4-Flash's parallel layout (batchgen.parallel_declaration):
        the one ``set_basic_config.deepseekv4_flash_server_layout`` resolves
        before this manager is built."""
        from batchgen.models.deepseek.deepseekv4_flash.set_basic_config import (
            deepseekv4_flash_server_layout,
        )
        from batchgen.parallel_declaration import DecodeGraphDeclaration

        return deepseekv4_flash_server_layout(self.world_size).declaration(
            DecodeGraphDeclaration.off()
        )

    def configure_prefill(self):
        if self.loaded_model_config is not None:
            self.loaded_model_config.phase = "prefill"
        start = time.perf_counter()
        self.model = DeepSeekV4FlashForCausalLM(self.loaded_model_config)
        self._load_model_skeleton()
        self._configure_moe_ranges(prefill=True, comm=None)
        self._config_attn_module()
        self._config_expert_module()
        self._config_lm_head_hook()
        self.model.eval()
        self.model.to(self.engine_config.Basic_Config.device_torch)
        if self.rank == 0:
            logging.info(
                "DeepSeek-V4-Flash prefill configured in %.2fs",
                time.perf_counter() - start,
            )
        return self.model, self.weight_copy_task

    def configure_decoding(self, padding_bsz=None, comm=None):
        del padding_bsz
        if self.loaded_model_config is not None:
            self.loaded_model_config.phase = "decode"
        start = time.perf_counter()
        self.model = DeepSeekV4FlashForCausalLM(self.loaded_model_config)
        self._load_model_skeleton()
        self._configure_moe_ranges(prefill=False, comm=comm)
        self._config_attn_module()
        self._config_expert_module()
        self._config_lm_head_hook()
        self.model.eval()
        self.model.to(self.engine_config.Basic_Config.device_torch)
        if self.rank == 0:
            logging.info(
                "DeepSeek-V4-Flash decode configured in %.2fs",
                time.perf_counter() - start,
            )
        return self.model, self.weight_copy_task

    def _load_model_skeleton(self):
        loaded = 0
        skipped = 0
        missing = []
        for key, param in self.model.named_parameters():
            ckpt_key = model_key_to_checkpoint_key(key)
            if ckpt_key in self.state_dict_name_map:
                skipped += 1
                continue
            if ckpt_key in self.skeleton_state_dict:
                param.data = self.skeleton_state_dict[ckpt_key]
                loaded += 1
            else:
                missing.append((key, ckpt_key))
        if self.rank == 0:
            logging.info(
                "DeepSeek-V4 skeleton loaded=%d skipped_bundle=%d missing=%d",
                loaded,
                skipped,
                len(missing),
            )
            if missing:
                logging.warning("DeepSeek-V4 missing skeleton samples: %s", missing[:20])

    def _configure_moe_ranges(self, prefill: bool, comm) -> None:
        if prefill:
            rank = 0
            world_size = 1
        else:
            rank = self.global_rank
            world_size = self.world_size
        for layer in self.model.model.layers:
            layer.mlp.configure_ep(rank, world_size, comm=comm)

    def _config_attn_module(self) -> None:
        for layer_idx, layer in enumerate(self.model.model.layers):
            persistent = f"attn_{layer_idx}" not in self.weight_copy_task.get("attn", [])
            layer.self_attn = DeepSeekV4FlashAttnWrapper(
                layer.self_attn,
                layer_idx,
                self.core_engine,
                self.engine_config,
                self.model_config,
                persistent=persistent,
            )
            layer.attn = layer.self_attn

    def _config_expert_module(self) -> None:
        for layer_idx, layer in enumerate(self.model.model.layers):
            shared_key = f"shared_expert_{layer_idx}"
            shared_persistent = shared_key not in self.weight_copy_task.get(
                "shared_expert", []
            )
            layer.mlp.shared_experts = DeepSeekV4FlashExpertWrapper(
                layer.mlp.shared_experts,
                layer_idx,
                -1,
                self.core_engine,
                self.engine_config,
                self.model_config,
                persistent=shared_persistent,
            )
            for expert_idx, expert in enumerate(layer.mlp.experts):
                routed_key = f"routed_expert_{layer_idx}_{expert_idx}"
                persistent = routed_key not in self.weight_copy_task.get(
                    "routed_expert", []
                )
                layer.mlp.experts[expert_idx] = DeepSeekV4FlashExpertWrapper(
                    expert,
                    layer_idx,
                    expert_idx,
                    self.core_engine,
                    self.engine_config,
                    self.model_config,
                    persistent=persistent,
                )

    def _lm_head_forward_pre_hook(self, module, input):
        del module
        return input[0][:, -1, :].unsqueeze(1)

    def _config_lm_head_hook(self) -> None:
        self.model.lm_head.register_forward_pre_hook(self._lm_head_forward_pre_hook)

    def phase_enter(self, key: PhaseKey, ctx: PhaseEnterContext):
        """Enter a phase by building its model and copy task."""
        if key.phase == "prefill":
            return self.configure_prefill()
        if key.phase == "decode":
            if ctx.comm is None:
                raise ValueError(
                    "decode phase_enter requires PhaseEnterContext.comm"
                )
            # configure_decoding deletes padding_bsz and does not size from it.
            return self.configure_decoding(comm=ctx.comm)
        raise ValueError(f"phase_enter: unsupported phase {key.phase!r}")

    def admit(self, key: PhaseKey, ctx: AdmitContext) -> None:
        """No manager-side admission work; worker-owned state handles each wave."""
        if key.phase not in ("prefill", "decode"):
            raise ValueError(f"admit: unsupported phase {key.phase!r}")

    def phase_exit(self, key: PhaseKey, mode: ExitMode) -> None:
        """Leave a phase; this build-always manager has no reusable state."""
        if key.phase not in ("prefill", "decode"):
            raise ValueError(f"phase_exit: unsupported phase {key.phase!r}")
        if mode not in (ExitMode.SUSPEND, ExitMode.RETIRE):
            raise ValueError(f"phase_exit: unsupported mode {mode!r}")
        # The worker resident guard is at lines 12076-12079;
        # this manager has no release-for-reuse seam, so SUSPEND is a no-op.
    def holds_instance(self, phase: str) -> bool:
        """Build-always manager retains no phase instance."""
        if phase not in ("prefill", "decode"):
            raise ValueError(f"holds_instance: unsupported phase {phase!r}")
        return False

    def configure_decode_dispatch_trace(self, debug, batch_sequences, rank) -> None:
        return None

    def flush_decode_dispatch_trace(self, reason, rank) -> None:
        return None

    def release_class_level_buffers(self) -> None:
        return None

    def prepare_model_attention_for_phase(self, model, phase) -> None:
        model.model._use_flash_attention_2 = phase == "decode"

    def legacy_decode_uses_mask_position_ids(self) -> bool:
        return True

    def prefill_profile_debug_key(self):
        return None

    def prefill_lmhead_fp32_debug_key(self):
        return None

    def reset_prefill_profile(self, enabled) -> None:
        return None

    def emit_prefill_profile_log(self, profile_topk, rank, local_rank, core_engine, weight_passes) -> None:
        return None

    def on_decode_step_metadata(self, cache_seqlens, index_topk) -> None:
        return None

    def on_decode_step_empty(self) -> None:
        return None

    def on_decode_round_cleanup(self) -> None:
        return None

    def log_prefill_timing(self) -> None:
        return None

    def log_decode_timing(self) -> None:
        return None
