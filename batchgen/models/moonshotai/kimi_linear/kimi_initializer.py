# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #

"""Kimi-Linear Initializer for BatchGen.

All-BF16 48B-A3B hybrid model: 20 KDA (linear attention) + 7 NoPE-MLA layers,
256 routed experts (BF16) + 1 shared. Adds a new "kda_attn" module type for
KDA attention weights. KV storage holds the primary MLA latent. KDA state
is managed Python-side (KimiLinearKDAWrapper pools), outside KV_Storage.
"""

import logging
import os
from typing import Tuple

import torch

from batchgen.config.config import EngineConfig, HostPagedKVConfig, ModelConfig
from batchgen.config.layer_truncation import apply_layer_truncation
from batchgen.config.model_registry import load_config
from batchgen.hardware.machine_family import (
    MachineFamily,
    classify_machine_family,
    detect_device_facts,
)

from .config import (
    KimiLinearConfig,
    is_k3_model_type,
    require_num_routed_experts,
)
from .dsa_runtime import require_servable_indexer
from .kv_layout import (
    FP8_PRIMARY_KV_DTYPE,
    MLA_KV_LORA_RANK,
    MLA_KV_ROPE_HEAD_DIM,
    MLA_LATENT_DIM,
    fp8_decode_padded_heads,
    primary_kv_layout,
    resolve_primary_kv_dtype,
)
from .machine_profile import dcp_query_weight_bytes
from .planner import (
    KimiLinearPlanner,
    check_decode_moe_layout_runnable,
    requested_attention_group_size,
)


class KimiLinearInitializer:
    """Initialize Kimi-Linear model for BatchGen inference."""

    @staticmethod
    def resolve_primary_kv_layout(
        model_name: str, requested: str | None
    ) -> HostPagedKVConfig:
        dtype = resolve_primary_kv_dtype(requested)
        return primary_kv_layout(dtype, is_k3="kimi-k3" in model_name.lower())

    def __init__(self, input_arguments):
        kv_dtype = resolve_primary_kv_dtype(getattr(input_arguments, "kv_dtype", None))

        # Unified BatchGen config (registry resolves local config.json,
        # including linear_attn_config).
        self.batchgen_config = load_config(input_arguments.huggingface_ckpt_name)

        # Name-pattern lookup drops data-driven fields (linear_attn_config);
        # the checkpoint config.json under --cache-dir is authoritative.
        _ckpt_dir = getattr(input_arguments, "cache_dir", None)
        if (
            getattr(self.batchgen_config, "linear_attn_config", None) is None
            and _ckpt_dir
        ):
            cfg_json = os.path.join(_ckpt_dir, "config.json")
            if os.path.isfile(cfg_json):
                self.batchgen_config = KimiLinearConfig.from_json(cfg_json)
                self.batchgen_config._name_or_path = (
                    input_arguments.huggingface_ckpt_name
                )

        # Kimi-K3 / K3.1 must reach KimiLinearConfig.from_json — it flattens
        # `text_config` and stamps the wrapper's model_type. If it did not, the
        # name-pattern registry shortcut (model_registry.py:232-238) has handed
        # us KimiLinearConfig() with its 48B DEFAULTS, which builds a model that
        # loads, runs, and is wrong.
        #
        # K3.1 is K3 plus the DSA indexer: it shares EVERY serving behaviour
        # keyed off `is_k3` (resident prefill, the streamed MXFP4 rings, the
        # TP8 latent/vocab sharding, the KDA state plan, the graph buckets), so
        # it must set the same flag. Reading `== "kimi_k3"` alone would route a
        # 2.8T K3.1 down the 48B testbed plan.
        self.is_k31 = self.batchgen_config.model_type == "kimi_k31"
        self.is_k3 = is_k3_model_type(self.batchgen_config.model_type)
        if kv_dtype == FP8_PRIMARY_KV_DTYPE and not self.is_k31:
            raise ValueError(
                f"{self.batchgen_config.model_type}: kv_dtype {kv_dtype!r} "
                "requires Kimi-K3.1 sparse MLA decode"
            )
        if "kimi-k3" in input_arguments.huggingface_ckpt_name.lower() \
                and not self.is_k3:
            raise RuntimeError(
                "Kimi-K3 identifier "
                f"{input_arguments.huggingface_ckpt_name!r} resolved to a "
                f"config with model_type={self.batchgen_config.model_type!r}, "
                "expected 'kimi_k3' or 'kimi_k31'. "
                f"Pass --cache-dir pointing at the checkpoint directory so its "
                "config.json is read; there is no K3 default config."
            )
        if self.is_k31:
            # K3.1 serves through the sparse (DSA) attention path: prefill and
            # decode write every token's index key to the auxiliary Host
            # region, and a query with more than index_topk keys attends only
            # to its indexer-selected ones (dsa_prefill / dsa_sparse_prefill /
            # dsa_decode, captured by the decode graph). Those kernels are
            # instantiated for the released indexer geometry; anything else is
            # refused here, before any weight is mapped.
            require_servable_indexer(self.batchgen_config.dsa())

        # Effective layer count (--debug-num-layers) is resolved HERE, once,
        # while the rich config is final and before any consumer reads it:
        # the engine ModelConfig projection, the K3 tensor map, the KDA/MLA
        # layer split, KV sizing and the planner all read num_hidden_layers
        # (and the sliced kda_layers/full_attn_layers) off this one object.
        apply_layer_truncation(
            self.batchgen_config,
            getattr(input_arguments, "debug_num_layers", None),
        )
        if kv_dtype == FP8_PRIMARY_KV_DTYPE:
            cfg = self.batchgen_config
            dense_layers = [
                layer for layer in range(cfg.num_hidden_layers)
                if cfg.is_mla_layer(layer) and not cfg.is_dsa_layer(layer)
            ]
            if dense_layers:
                raise ValueError(
                    f"{cfg.model_type}: kv_dtype {kv_dtype!r} requires sparse MLA "
                    f"in every primary KV layer; dense layer indices: {dense_layers}"
                )

        # Model instantiation config (same class; structure from config.json).
        self.loaded_model_config = self.batchgen_config
        self.loaded_model_config._name_or_path = input_arguments.huggingface_ckpt_name

        self.host_kv_cache_size = input_arguments.host_kv_cache_size
        self.host_kv_cache_byte_size = input_arguments.host_kv_cache_size * (1024**3)
        self.global_kv_cache_size_gb = input_arguments.global_host_kv_cache_size_gb

        self.local_rank = input_arguments.local_rank
        self.global_rank = input_arguments.global_rank
        self.world_size = input_arguments.world_size
        self.distributed_weight_config = getattr(
            input_arguments, "distributed_weight_config", None
        )
        self.distributed_weight_sharded = bool(self.distributed_weight_config)
        if self.distributed_weight_sharded and (
            not self.is_k3 or self.world_size not in (16, 32)
        ):
            raise ValueError(
                "K3 distributed host weights require model_type='kimi_k3' "
                "and world_size=16 (2 nodes) or world_size=32 (4 nodes)"
            )
        # Weight transport is selected in the distributed store config, not by
        # an env var. Re-reading the (small) JSON here keeps the allowed-value
        # check in the one loader that already validates the store.
        self.distributed_weight_transport = "host_rdma"
        if self.distributed_weight_sharded:
            from .distributed_weight_store import load_distributed_weight_config

            distributed_config = load_distributed_weight_config(
                self.distributed_weight_config
            )
            if distributed_config["num_nodes"] * 8 != self.world_size:
                raise ValueError(
                    "distributed weight config topology does not match "
                    f"world_size={self.world_size}: "
                    f"num_nodes={distributed_config['num_nodes']}"
                )
            self.distributed_weight_transport = distributed_config["transport"]
        self.enable_hugetlbfs = os.environ.get("BATCHGEN_ENABLE_HUGETLBFS", "0") == "1"
        logging.info(f"Enable hugetlbfs: {self.enable_hugetlbfs}")

        self.model_config = self._parse_model_config()

        self.engine_config = EngineConfig()
        self.engine_config = self._set_basic_config(
            self.engine_config, input_arguments, kv_dtype
        )
        layout = primary_kv_layout(kv_dtype, is_k3=self.is_k3)
        planned_layout = getattr(input_arguments, "primary_kv_layout", None)
        if planned_layout is not None:
            if planned_layout != layout:
                raise ValueError(
                    f"{input_arguments.huggingface_ckpt_name}: planned primary KV "
                    f"layout does not match the model layout for kv_dtype {kv_dtype!r}"
                )
            layout = planned_layout
        self.engine_config.Host_Paged_KV_Config = layout
        self._default_engine_config()
        # M2b: decode head-parallel TP degree G (attention_group_size). A
        # distributed K3 store is only valid with TP8: each node's eight
        # workers own disjoint 112-expert ingress shards and the node-local
        # group reconstructs the current layer.
        requested_G = requested_attention_group_size(
            prefill_tp=getattr(input_arguments, "prefill_attention_tp", None),
            decode_tp=getattr(input_arguments, "decode_attention_tp", None),
            environ=os.environ,
        )
        prefill_tp = getattr(input_arguments, "prefill_attention_tp", None)
        if (self.is_k31 and self.world_size == 8
                and getattr(input_arguments, "decode_attention_tp", None) is None
                and prefill_tp in (None, 1)
                and classify_machine_family(self.device_facts) == MachineFamily.B300
                and self.device_facts.total_memory_bytes >= 250 * (1 << 30)):
            requested_G = 8
        if self.distributed_weight_sharded:
            if requested_G != 8 and self.global_rank == 0:
                logging.warning(
                    "[K3] distributed host weights require attention_group_size=8; "
                    "overriding requested G=%d",
                    requested_G,
                )
            G = 8
        else:
            G = requested_G
        from batchgen.ops.attention.mla import paged_decode, sparse_dispatch

        decode_graph_capturable = kv_dtype == FP8_PRIMARY_KV_DTYPE or (
            paged_decode.graph_capturable()
            and (not self.is_k31 or sparse_dispatch.graph_capturable())
        )
        self.engine_config.Basic_Config.distributed_weight_sharded = (
            self.distributed_weight_sharded
        )
        self.engine_config.Basic_Config.distributed_weight_transport = (
            self.distributed_weight_transport
        )
        # Server-level prefill MoE mode (--prefill-moe-mode); the manager
        # returns it as its default and validates it against the topology.
        self.engine_config.Basic_Config.prefill_moe_mode = getattr(
            input_arguments, "prefill_moe_mode", None
        )
        self.engine_config.Basic_Config.prefill_moe_ep = getattr(
            input_arguments, "prefill_moe_ep", None
        )
        self.engine_config.Basic_Config.prefill_moe_tp = getattr(
            input_arguments, "prefill_moe_tp", None
        )
        # Handoff 5 of 5 for --decode-moe-tp: the planner reads it when it
        # resolves the decode MoE slot of the server layout below.
        self.engine_config.Basic_Config.decode_moe_tp = getattr(
            input_arguments, "decode_moe_tp", None
        )
        self.engine_config.Basic_Config.decode_attention_cp = bool(
            getattr(input_arguments, "decode_attention_cp", False)
        )
        self.engine_config.Basic_Config.decode_custom_allreduce = bool(
            getattr(input_arguments, "decode_custom_allreduce", False)
        )
        self.engine_config.Basic_Config.decode_comm_backend = getattr(
            input_arguments, "decode_comm_backend", None
        )
        replica_bytes = 0
        if self.is_k31 and self.engine_config.Basic_Config.decode_attention_cp and G == 8:
            cfg = self.batchgen_config
            replica_bytes = dcp_query_weight_bytes(
                layers=cfg.num_dsa_layers, heads=cfg.num_attention_heads,
                q_head_dim=cfg.qk_nope_head_dim + cfg.qk_rope_head_dim,
                q_lora_rank=cfg.q_lora_rank, nope_dim=cfg.qk_nope_head_dim,
                kv_lora_rank=cfg.kv_lora_rank,
            )
        self.planner = KimiLinearPlanner(
            replicated_query_bytes=replica_bytes,
            is_k3=self.is_k3,
            attention_group_size=G,
            prefill_attention_group_size=prefill_tp,
            device_facts=self.device_facts,
            enable_deepep=getattr(input_arguments, "enable_deepep", False),
            k3_moe_decode_impl=getattr(
                input_arguments, "k3_moe_decode_impl", None),
            decode_graph_capturable=decode_graph_capturable,
            num_kda_slots=getattr(input_arguments, "num_kda_slots", None),
            planned_row_context=getattr(input_arguments, "planned_row_context", None),
            gpu_memory_frac=getattr(input_arguments, "gpu_memory_frac", None),
        )
        if self.global_rank == 0:
            logging.info(f"KimiLinearPlanner attention_group_size (G) = {G}")
        self.engine_config = self.planner.generate_config(
            self.engine_config, self.model_config.model_type
        )
        if kv_dtype == FP8_PRIMARY_KV_DTYPE:
            from batchgen.contracts.parallel_declaration import KV_CONTEXT_PARALLEL

            attention = self.engine_config.Basic_Config.server_layout.decode.attention
            total_heads = self.batchgen_config.num_attention_heads
            self.primary_kv_decode_heads = (
                total_heads if attention.kv_shard == KV_CONTEXT_PARALLEL
                else total_heads // attention.group_size
            )
            fp8_decode_padded_heads(
                self.primary_kv_decode_heads,
                device=torch.device("cuda"),
            )
        # Handoff 5 of 5 (InputArguments -> Module_Batching_Config): the
        # expert-store shuffle and the native-FP4 shard build both read the
        # on-disk expert layout from here.
        self.engine_config.Module_Batching_Config.expert_weight_layout = (
            getattr(input_arguments, "expert_weight_layout", "auto"))
        # The routed-expert ring slots carry what the prefill MoE slot streams:
        # whole checkpoint experts (EP / replicated), or this rank's
        # tensor-parallel slice of each expert as the four fused-kernel
        # operands, which the copy engine fills by its copy plan.
        from .planner import prefill_moe_path

        if prefill_moe_path(
            self.engine_config.Basic_Config.server_layout.prefill.moe
        ) == "streamed_tp":
            from .k3.tensor_map import k3_routed_expert_tp_slot

            # One layer holds the same per-rank share, as under EP (112
            # whole experts = 896/8): here that share is every expert's 1/8
            # slice, the same bytes in 896 slots. Shapes come from the
            # checkpoint config, like the EP slot's (k3_module_shapes).
            gpu_buffers = self.engine_config.GPU_Buffer_Config
            (
                gpu_buffers.module_shapes["routed_expert"],
                gpu_buffers.tensor_dtypes["routed_expert"],
                _slots_per_layer,
            ) = k3_routed_expert_tp_slot(
                self.batchgen_config,
                self.engine_config.Basic_Config.server_layout.prefill.moe.group_size,
            )
        # A resolved decode MoE slot this build cannot run (tensor-parallel
        # MoE off the native FP4 implementation, or off the K3 branch) is
        # refused here, before any model object exists.
        check_decode_moe_layout_runnable(
            self.engine_config.Basic_Config.server_layout,
            is_k3=self.is_k3,
            decode_impl=self.engine_config.Module_Batching_Config.k3_moe_decode_impl,
        )
        if self.distributed_weight_transport == "hierarchical_gdr":
            # S4: hierarchical_gdr always runs the engine-bound replica
            # seam, which lands each frame's cross-node broadcast in ring
            # slots, one collective per frame: the routed ring must hold
            # two frames of this slot's expert block (one landing, one
            # being consumed).
            group_size = int(
                self.engine_config.Basic_Config.server_layout.decode.attention.group_size
            )
            num_experts = int(self.model_config.num_local_experts)
            if num_experts % group_size:
                raise ValueError(
                    f"{num_experts} routed experts do not split over "
                    f"{group_size} slots"
                )
            slots = self.engine_config.GPU_Buffer_Config.num_prefill_module_buffer[
                "routed_expert"
            ]
            if slots < 2 * (num_experts // group_size):
                raise ValueError(
                    f"hierarchical_gdr requires two routed expert frames, "
                    f"but the planner provided only {slots} slots"
                )
        if self.global_rank == 0:
            logging.info(
                "K3 distributed weight transport = "
                f"{self.distributed_weight_transport}"
            )
            logging.info(f"Engine config after planning: {self.engine_config}")

        self.shm_name = input_arguments.shm_name
        self.tensor_meta_shm_name = input_arguments.tensor_meta_shm_name

    def _set_basic_config(self, engine_config: EngineConfig, args, kv_dtype: str) -> EngineConfig:
        """Basic engine config for hybrid module types and resolved KV storage."""
        engine_config.Basic_Config.device = args.device
        engine_config.Basic_Config.device_torch = torch.device(f"cuda:{args.device}")

        engine_config.Basic_Config.weight_dtype = "bfloat16"
        engine_config.Basic_Config.weight_dtype_torch = torch.bfloat16

        engine_config.Basic_Config.kv_dtype = kv_dtype
        engine_config.Basic_Config.kv_dtype_torch = getattr(torch, kv_dtype)

        engine_config.Basic_Config.activation_dtype = "bfloat16"
        engine_config.Basic_Config.activation_dtype_torch = torch.bfloat16

        # Module types: NoPE-MLA attention + KDA attention + experts
        engine_config.Basic_Config.module_types = [
            "attn", "kda_attn", "routed_expert", "shared_expert",
        ]

        engine_config.Basic_Config.padding_length = args.padding_length
        engine_config.Basic_Config.max_decoding_length = args.max_decoding_length
        engine_config.Basic_Config.world_size = args.world_size
        engine_config.Basic_Config.rank = args.rank
        engine_config.Basic_Config.num_queries = getattr(args, "num_queries", 1)
        engine_config.Basic_Config.num_threads = 0

        gpu_arch = getattr(args, "gpu_arch", "hopper")
        if gpu_arch and gpu_arch.lower() not in ["hopper", "ampere", "blackwell"]:
            raise ValueError("Currently gpu_arch must be 'hopper', 'ampere', or 'blackwell'")
        engine_config.Basic_Config.gpu_arch = gpu_arch.lower() if gpu_arch else "hopper"

        return engine_config

    def _default_engine_config(self):
        """KV storage layout + module weight shapes for the C++ engine."""
        # The planner classifies these facts into a machine family when the
        # plan is machine-dependent (attention TP8).
        self.device_facts = detect_device_facts(
            self.engine_config.Basic_Config.device
        )
        logging.info(
            "Current device: compute capability %s, %d SMs, total memory "
            "%.2f GB, host %s",
            self.device_facts.compute_capability,
            self.device_facts.sm_count,
            self.device_facts.total_memory_bytes / (1024 ** 3),
            self.device_facts.cpu_arch,
        )

        cfg = self.batchgen_config
        hidden_size = cfg.hidden_size                    # 48B 2304 / K3 7168
        moe_intermediate = cfg.moe_intermediate_size     # 48B 1024 / K3 3072
        kv_lora_rank = cfg.kv_lora_rank                  # 512 (both)
        qk_rope_head_dim = cfg.qk_rope_head_dim          # 64  (both)
        num_heads = cfg.num_attention_heads              # 48B 32   / K3 96
        qk_nope_head_dim = cfg.qk_nope_head_dim          # 128 (both)
        v_head_dim = cfg.v_head_dim                      # 128 (both)
        compressed_kv_dim = kv_lora_rank + qk_rope_head_dim
        if compressed_kv_dim != MLA_LATENT_DIM:
            raise ValueError(
                f"Primary MLA latent dimension {compressed_kv_dim} does not match "
                f"the supported layout dimension {MLA_LATENT_DIM}"
            )
        if (
            self.engine_config.Basic_Config.kv_dtype == FP8_PRIMARY_KV_DTYPE
            and (kv_lora_rank, qk_rope_head_dim) != (MLA_KV_LORA_RANK, MLA_KV_ROPE_HEAD_DIM)
        ):
            raise ValueError(
                f"fp8_e4m3 primary MLA latent dimensions {kv_lora_rank}+{qk_rope_head_dim} "
                f"do not match {MLA_KV_LORA_RANK}+{MLA_KV_ROPE_HEAD_DIM}"
            )

        lac = getattr(cfg, "linear_attn_config", None) or {}
        kda_num_heads = lac.get("num_heads", 32)         # 48B 32   / K3 96
        kda_head_dim = lac.get("head_dim", 128)          # 128 (both)
        kda_proj = kda_num_heads * kda_head_dim          # 48B 4096 / K3 12288
        conv_w = lac.get("short_conv_kernel_size", 4)

        # ---- KV cache (MLA latent KV per token; KDA layers never append) ----
        self.engine_config.KV_Storage_Config.reserved_length = (
            self.engine_config.Basic_Config.padding_length
            + self.engine_config.Basic_Config.max_decoding_length
        )
        self.engine_config.KV_Storage_Config.slot_byte_size = (
            self.engine_config.KV_Storage_Config.reserved_length
            * self.engine_config.Host_Paged_KV_Config.bytes_per_token
        )
        self.engine_config.KV_Storage_Config.num_host_slots = (
            self.host_kv_cache_byte_size
            // self.engine_config.KV_Storage_Config.slot_byte_size
            // self.model_config.num_hidden_layers
        )
        self.engine_config.KV_Storage_Config.storage_byte_size = (
            self.host_kv_cache_byte_size
        )
        logging.info(
            f"Number of host kv slots: "
            f"{self.engine_config.KV_Storage_Config.num_host_slots}"
        )

        self.engine_config.GPU_Buffer_Config.kv_buffer_num_tokens = (
            self.engine_config.Module_Batching_Config.attn_decoding_micro_batch_size
            * (
                self.engine_config.Basic_Config.max_decoding_length
                + self.engine_config.Basic_Config.padding_length
            )
        )

        # ---- Module shapes ----
        if self.is_k3:
            # K3 shapes live next to the K3 name map so the two cannot drift.
            # reconcile_k3_checkpoint proves sum(shape x dtype) equals the
            # checkpoint's per-tensor shapes and dtypes exactly (verified: 0
            # delta and 0 tensor mismatches against the released
            # 1,560,860,324,864 B checkpoint, all 497,220 tensors).
            # if/else, not an early return: an early return would silently skip
            # anything appended to this method later on the K3 path only.
            from .k3.tensor_map import k3_module_shapes, validate_k3_config

            validate_k3_config(cfg)
            (
                self.engine_config.GPU_Buffer_Config.module_shapes,
                self.engine_config.GPU_Buffer_Config.weight_dtypes,
                self.engine_config.GPU_Buffer_Config.tensor_dtypes,
            ) = k3_module_shapes(cfg)
        else:
            q_head_dim = qk_nope_head_dim + qk_rope_head_dim  # 192
            self.engine_config.GPU_Buffer_Config.module_shapes = {
                # NoPE-MLA (q_lora_rank=None → direct q_proj)
                "attn": {
                    "q_proj.weight": [num_heads * q_head_dim, hidden_size],
                    "kv_a_proj_with_mqa.weight": [compressed_kv_dim, hidden_size],
                    "kv_a_layernorm.weight": [kv_lora_rank],
                    "kv_b_proj.weight": [num_heads * (qk_nope_head_dim + v_head_dim), kv_lora_rank],
                    "o_proj.weight": [hidden_size, num_heads * v_head_dim],
                },
                # KDA attention
                "kda_attn": {
                    "q_proj.weight": [kda_proj, hidden_size],
                    "k_proj.weight": [kda_proj, hidden_size],
                    "v_proj.weight": [kda_proj, hidden_size],
                    "q_conv1d.weight": [kda_proj, 1, conv_w],
                    "k_conv1d.weight": [kda_proj, 1, conv_w],
                    "v_conv1d.weight": [kda_proj, 1, conv_w],
                    "A_log": [kda_num_heads],
                    "f_a_proj.weight": [kda_head_dim, hidden_size],
                    "f_b_proj.weight": [kda_proj, kda_head_dim],
                    "dt_bias": [kda_proj],
                    "b_proj.weight": [kda_num_heads, hidden_size],
                    "g_a_proj.weight": [kda_head_dim, hidden_size],
                    "g_b_proj.weight": [kda_proj, kda_head_dim],
                    "o_norm.weight": [kda_head_dim],
                    "o_proj.weight": [hidden_size, kda_proj],
                },
                # BF16 routed experts (w1/w3: gate/up, w2: down)
                "routed_expert": {
                    "w1.weight": [moe_intermediate, hidden_size],
                    "w2.weight": [hidden_size, moe_intermediate],
                    "w3.weight": [moe_intermediate, hidden_size],
                },
                # BF16 shared expert
                "shared_expert": {
                    "gate_proj.weight": [moe_intermediate, hidden_size],
                    "up_proj.weight": [moe_intermediate, hidden_size],
                    "down_proj.weight": [hidden_size, moe_intermediate],
                },
            }

            self.engine_config.GPU_Buffer_Config.weight_dtypes = {
                "attn": torch.bfloat16,
                "kda_attn": torch.bfloat16,
                "routed_expert": torch.bfloat16,
                "shared_expert": torch.bfloat16,
            }

            # Per-tensor dtype overrides.
            # A_log and dt_bias are F32 in the 48B checkpoint; o_norm.weight is
            # NOT — it ships BF16[128] (256 B), verified from the 48B shard
            # headers. Declaring it float32 sized the GPU slot at 512 B, which
            # is a live 256 B under-copy the moment `kda_attn` becomes a
            # streamed ring: blocking_copy_ writes the host byte size with no
            # bound check (HtoD_Engine.cu:232-238), leaving the slot's second
            # half at its zeros init and reinterpreting two BF16 values as one
            # F32. The resident path reads the checkpoint dtype from the host
            # side instead.
            self.engine_config.GPU_Buffer_Config.tensor_dtypes = {
                "attn": {
                    "kv_a_layernorm.weight": torch.bfloat16,
                },
                "kda_attn": {
                    "A_log": torch.float32,
                    "dt_bias": torch.float32,
                },
            }

    def _parse_model_config(self) -> ModelConfig:
        cfg = self.batchgen_config
        model_config = ModelConfig()
        model_config.model_type = cfg.model_type
        model_config.num_hidden_layers = cfg.num_hidden_layers
        model_config.num_local_experts = require_num_routed_experts(cfg)
        model_config.num_attention_heads = cfg.num_attention_heads
        model_config.num_key_value_heads = cfg.num_key_value_heads
        model_config.head_dim = getattr(cfg, "head_dim", 128)
        model_config.compressed_kv_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim
        return model_config

    def warmup_primary_kv_decode(self) -> None:
        """Validate and launch the primary paged MLA kernel before readiness."""
        if getattr(self, "primary_kv_decode_heads", None) is not None:
            flat = self.engine_config.Host_Paged_KV_Config.storage_dtype == FP8_PRIMARY_KV_DTYPE
            if flat:
                self._warmup_flat_mla()
            else:
                self._warmup_packed_mla()
            logging.info(
                "Rank %d: [K3_STARTUP] Loaded and warmed primary KV backend %s",
                self.global_rank, "trtllm_gen_mla" if flat else "flash_mla",
            )
            return
        # Validate the Hopper backend's symbols before the dispatch warmup.
        try:
            import flash_mla
        except ImportError as e:
            raise RuntimeError(
                f"Rank {self.global_rank}: required Kimi-K3 extension "
                f"flash_mla failed to load - {e}"
            ) from e
        for symbol in ("flash_mla_with_kvcache", "get_mla_metadata"):
            if not callable(getattr(flash_mla, symbol, None)):
                raise RuntimeError(
                    f"Rank {self.global_rank}: required Kimi-K3 extension flash_mla is "
                    f"missing callable {symbol}"
                )
        self._warmup_paged_mla()
        logging.info(
            f"Rank {self.global_rank}: [K3_STARTUP] "
            "Loaded and warmed runtime extension flash_mla"
        )

    def _warmup_flat_mla(self) -> None:
        from batchgen.ops.attention.mla.trtllm_gen_mla import trtllm_gen_mla_decode
        from batchgen.contracts.parallel_declaration import KV_CONTEXT_PARALLEL

        device = torch.device("cuda", torch.cuda.current_device())
        layout = self.engine_config.Host_Paged_KV_Config
        attention = self.engine_config.Basic_Config.server_layout.decode.attention
        context_parallel = attention.kv_shard == KV_CONTEXT_PARALLEL
        top_k = int(self.batchgen_config.dsa().index_topk)
        if context_parallel:
            top_k = (top_k + attention.group_size - 1) // attention.group_size
        query = torch.zeros(
            (1, 1, self.primary_kv_decode_heads, MLA_LATENT_DIM),
            dtype=torch.float8_e4m3fn, device=device,
        )
        blocked_k = torch.zeros(
            (1, layout.page_size, 1, layout.k_head_dim),
            dtype=torch.float8_e4m3fn, device=device,
        )
        trtllm_gen_mla_decode(
            query, blocked_k,
            torch.zeros((1, 1, top_k), dtype=torch.int32, device=device),
            torch.ones(1, dtype=torch.int32, device=device),
            kv_lora_rank=512, max_seq_len=top_k,
            softmax_scale=MLA_LATENT_DIM ** -0.5, sparse_top_k=top_k,
            return_lse=context_parallel,
        )
        torch.cuda.synchronize(device)

    def _warmup_packed_mla(self) -> None:
        from .primary_kv_decode import decode_packed_primary_kv

        device = torch.device("cuda", torch.cuda.current_device())
        layout = self.engine_config.Host_Paged_KV_Config
        query = torch.zeros(
            (1, 1, self.primary_kv_decode_heads, MLA_LATENT_DIM),
            dtype=torch.bfloat16, device=device,
        )
        blocked_k = torch.zeros(
            (1, layout.page_size, layout.num_k_heads, layout.k_head_dim),
            dtype=torch.uint8, device=device,
        )
        indices = torch.zeros((1, 1), dtype=torch.int32, device=device)
        lengths = torch.ones((1,), dtype=torch.int32, device=device)
        decode_packed_primary_kv(
            query, blocked_k, indices, indices, lengths, MLA_LATENT_DIM ** -0.5,
        )
        torch.cuda.synchronize(device)

    def _warmup_paged_mla(self) -> None:
        """Launch the exact K3 decode kernel once before HTTP readiness."""
        from batchgen.ops.attention.mla.paged_decode import mla_paged_decode

        device = torch.device("cuda", torch.cuda.current_device())
        layout = self.engine_config.Host_Paged_KV_Config
        kv_dtype = self.engine_config.Basic_Config.kv_dtype_torch
        cache_seqlens = torch.ones((1,), dtype=torch.int32, device=device)
        query = torch.zeros(
            (1, 1, 12, layout.k_head_dim), dtype=kv_dtype, device=device
        )
        blocked_k = torch.zeros(
            (1, layout.page_size, layout.num_k_heads, layout.k_head_dim),
            dtype=kv_dtype, device=device,
        )
        block_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
        mla_paged_decode(
            query,
            blocked_k,
            block_table,
            cache_seqlens,
            MLA_KV_LORA_RANK,
            layout.k_head_dim ** -0.5,
        )
        torch.cuda.synchronize(device)

    def Init(self, weights_storage) -> Tuple:
        """Initialize the core engine. Returns
        (core_engine, engine_config, model_config, loaded_model_config)."""
        from batchgen.runtime.native_loader import core_engine

        try:
            torch.cuda.set_device(self.local_rank)
            if self.global_rank == 0:
                logging.info(f"Engine config: {self.engine_config}")

            self.core_engine = core_engine.batchgen(
                self.engine_config, self.model_config, weights_storage
            )
            logging.info("Core engine created")
            self.core_engine.Init()
            logging.info("Core engine initialized")
        except Exception as e:
            logging.error(f"Error during initialization: {e}")
            raise e

        return (
            self.core_engine,
            self.engine_config,
            self.model_config,
            self.loaded_model_config,
        )
