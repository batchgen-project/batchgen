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

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch


def detect_gpu_arch() -> str:
    """Return the architecture family for the active CUDA device."""
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA devices available for GPU architecture detection")

    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) == (12, 0):
        arch = "sm120"
    elif major == 10:
        arch = "blackwell"
    elif (major, minor) == (9, 0):
        arch = "hopper"
    elif major == 8:
        arch = "ampere"
    else:
        raise RuntimeError(
            f"Unsupported GPU architecture: compute capability {major}.{minor}"
        )

    logging.getLogger(__name__).info(
        "Auto-detected GPU architecture: %s (compute capability %d.%d)",
        arch,
        major,
        minor,
    )
    return arch


# Basic configuration section
@dataclass
class BasicConfig:
    log_level: str = "info"
    weight_dtype: Optional[str] = None
    weight_dtype_torch: Optional[Any] = None
    kv_dtype: Optional[str] = None
    kv_dtype_torch: Optional[Any] = None
    attention_dtype: Optional[str] = None
    activation_dtype: Optional[str] = None
    activation_dtype_torch: Optional[Any] = None
    device: Optional[str] = None
    device_torch: Optional[Any] = None
    # 3 = decoupled GPU decode (decoding_continuous), the deployed path.
    # 0/1/2 are selectable only explicitly and currently non-executable.
    attn_mode: int = 3
    module_types: Optional[List[str]] = None
    num_threads: Optional[int] = 0
    max_prompt_length: Optional[int] = None
    padding_length: Optional[int] = None  # Deprecated alias; use max_prompt_length.
    max_decoding_length: Optional[int] = None
    max_model_len: Optional[int] = None
    num_queries: Optional[int] = None
    rank: Optional[int] = None
    world_size: Optional[int] = None
    gpu_arch: Optional[str] = None
    distributed_weight_sharded: bool = False
    # Server-level prefill MoE mode (--prefill-moe-mode). None = the model's
    # default (streaming); every prefill wave of the server uses one mode.
    prefill_moe_mode: Optional[str] = None
    # Decode-only opt-in fixed expert placement/replication (--decode-eplb-mode
    # / --decode-eplb-map); "off" = the model's default decode placement.
    decode_eplb_mode: str = "off"
    decode_eplb_map: Optional[str] = None
    # --prefill-moe-ep: the ranks one prefill expert partition spans, for
    # models whose planner takes it; None = the planner's default.
    prefill_moe_ep: Optional[int] = None
    # --prefill-moe-tp: the ranks one prefill MoE tensor-parallel group spans
    # (streamed experts at a 1/group slice); None = the planner's default.
    prefill_moe_tp: Optional[int] = None
    # --decode-moe-tp: the ranks one decode MoE tensor-parallel group spans,
    # for models whose planner implements it; None = the planner's default.
    decode_moe_tp: Optional[int] = None
    # --decode-attention-cp: decode context parallel inside the decode
    # attention group, for models whose planner implements it.
    decode_attention_cp: bool = False
    decode_custom_allreduce: bool = False
    decode_comm_backend: Optional[str] = None
    # The server's two phase layouts (parallel_declaration.ServerLayout),
    # resolved by the model's planner before the model manager is built; the
    # manager is built for exactly this layout.
    server_layout: Optional[Any] = None
    enable_cuda_graphs: bool = False  # Default off (128K+ NCCL corruption when graph warmup runs MoE AllGather)
    cuda_graph_bucket_sizes: Optional[List[int]] = None
    flash_host_pages_memfd_identity: Optional[tuple[int, int]] = None

    @staticmethod
    def _str_to_torch_dtype(dtype_str: str) -> Any:
        """Convert string dtype to torch dtype"""
        dtype_map = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float8_e4m3fn": torch.float8_e4m3fn,
            "float8_e5m2": torch.float8_e5m2,
        }
        return dtype_map.get(dtype_str, None)

    def get_max_prompt_length(self) -> Optional[int]:
        return self.max_prompt_length if self.max_prompt_length is not None else self.padding_length

    def set_max_prompt_length(self, value: Optional[int]) -> None:
        self.max_prompt_length = value
        self.padding_length = value
    
    def __str__(self):
        return (
            f"BasicConfig:\n"
            f"  log_level: {self.log_level}\n"
            f"  weight_dtype: {self.weight_dtype}\n"
            f"  kv_dtype: {self.kv_dtype}\n"
            f"  activation_dtype: {self.activation_dtype}\n"
            f"  device: {self.device}\n"
            f"  attn_mode: {self.attn_mode}\n"
            f"  module_types: {self.module_types}\n"
            f"  num_threads: {self.num_threads}\n"
            f"  max_prompt_length: {self.get_max_prompt_length()}\n"
            f"  max_decoding_length: {self.max_decoding_length}\n"
            f"  num_queries: {self.num_queries}\n"
            f"  rank: {self.rank}\n"
            f"  world_size: {self.world_size}\n"
            f"  gpu_arch: {self.gpu_arch}\n"
            f"  distributed_weight_sharded: {self.distributed_weight_sharded}\n"
            f"  decode_eplb_mode: {self.decode_eplb_mode}\n"
            f"  decode_eplb_map: {self.decode_eplb_map}"
        )


# Module batching configuration section
@dataclass
class ModuleBatchingConfig:
    global_batch_size: Optional[int] = 0
    # Token-based prefill config (for prepack mode, always recommended)
    prefill_micro_batch_token_cap: int = 131_072  # Max tokens per prefill micro-batch (= max_position_embeddings)
    # Per-micro-batch token cap of every prefill wave of a server started
    # with --prefill-moe-mode resident_ep; 0 = no separate bound. Set by the
    # model planner; read only by prefill_token_cap_for_mode.
    resident_ep_prefill_token_cap: int = 0
    k3_resident_prefill_chunk_rows: int = 0  # 0 = the 256-row large-pass clamp
    # Decode-MoE implementation: "marlin" (grouped-marlin resident) or
    # "flashinfer_trtllm" (fused trtllm-gen SiTU, the native FP4 path). The
    # planner sets it from the server argument, resolving an unset value by
    # machine family. The decode MoE SCHEME is not here: it comes from the
    # resolved PhaseLayout (K5).
    k3_moe_decode_impl: str = "marlin"
    # How the experts are laid out ON DISK in the checkpoint this server
    # reads: "native" (released MXFP4 order, uint8 containers) or "marlin"
    # (repacked for the marlin GEMM, int32 marlin_qw). The initializer sets
    # it from the server argument; the native-FP4 decode path requires
    # "native" and refuses anything else by name, since the two are
    # different ORDERS and reading the wrong one is silently wrong output.
    expert_weight_layout: str = "auto"
    # Kimi-K3: TP-shard routed_expert_down/up_proj across the attention TP
    # group (DECODE_CONCURRENCY_PLAN.md). Set by the planner.
    k3_shard_latent_projections: bool = False
    k3_shard_vocab_parallel: bool = False  # vocab-parallel embed_tokens / lm_head across the attention TP group
    # A model planner that only implements the padded eager prefill layout
    # declares False; the worker then serves prefill through the micro-batch
    # path instead of prepacked chunks (K5: layouts are declared, never probed).
    prefill_prepack_supported: bool = True
    # Kimi-K3 slice 3: DeepEP low-latency EP exchange in the decode graph (needs the
    # K3 DeepEP build + NVSHMEM env; planner-set, see batchgen/ops/moe/deepep_ll.py).
    k3_deepep_ll: bool = False
    prepack_row_capacity: Optional[int] = None  # Token budget per packed row (None = no limit)
    # In-wave prefix pool: prefill HBM kept for one prepacked forward; the
    # rest of free prefill HBM becomes the pool (0 = pool off). Planner-set.
    prefill_prefix_pool_workspace_bytes: int = 0
    # Sequence-count based prefill config (for non-prepack mode)
    attn_prefill_micro_batch_size: Optional[int] = 0
    MoE_prefill_micro_batch_size: Optional[int] = 0
    expert_prefill_batch_size_upper_bound: Optional[int] = 0
    attn_decoding_micro_batch_size: Optional[int] = 0
    MoE_decoding_micro_batch_size: Optional[int] = 0
    expert_decoding_batch_size_upper_bound: Optional[int] = 0

    def __str__(self):
        return (
            f"ModuleBatchingConfig:\n"
            f"  global_batch_size: {self.global_batch_size}\n"
            f"  prefill_micro_batch_token_cap: {self.prefill_micro_batch_token_cap}\n"
            f"  prepack_row_capacity: {self.prepack_row_capacity}\n"
            f"  attn_prefill_micro_batch_size: {self.attn_prefill_micro_batch_size}\n"
            f"  MoE_prefill_micro_batch_size: {self.MoE_prefill_micro_batch_size}\n"
            f"  expert_prefill_batch_size_upper_bound: {self.expert_prefill_batch_size_upper_bound}\n"
            f"  attn_decoding_micro_batch_size: {self.attn_decoding_micro_batch_size}\n"
            f"  MoE_decoding_micro_batch_size: {self.MoE_decoding_micro_batch_size}\n"
            f"  expert_decoding_batch_size_upper_bound: {self.expert_decoding_batch_size_upper_bound}"
        )


def prefill_token_cap_for_mode(batching, mode: Optional[str]) -> int:
    """Per-micro-batch prefill token cap of a wave in prefill MoE ``mode``.

    The one reader of the two planner caps. ``prefill_micro_batch_token_cap``
    bounds every streamed wave (and every wave of a model without prefill MoE
    modes, ``mode=None``). A resident-EP wave preallocates its FP32 MoE output
    from its cap, so it runs under the planner's resident cap when one is set
    (0 plans no separate bound). Nothing writes either field after the
    planner.
    """
    if mode == "resident_ep":
        resident_cap = int(batching.resident_ep_prefill_token_cap)
        if resident_cap > 0:
            return resident_cap
    return int(batching.prefill_micro_batch_token_cap)


# GPU buffer configuration section
@dataclass
class GPUBufferConfig:
    num_prefill_module_buffer: Union[int, Dict[str, int]] = 0
    num_decoding_module_buffer: Union[int, Dict[str, int]] = 0
    num_k_buffer: int = 0
    num_v_buffer: int = 0
    kv_buffer_num_tokens: int = 0
    module_shapes: Dict[str, Any] = field(default_factory=dict)
    weight_dtypes: Dict[str, Any] = field(default_factory=dict)  # Per-module dtype (torch.dtype)
    # Per-tensor dtype override: {module_type: {tensor_name: torch.dtype}}
    # Takes precedence over weight_dtypes when specified
    tensor_dtypes: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def __str__(self):
        return (
            f"GPUBufferConfig:\n"
            f"  num_prefill_module_buffer: {self.num_prefill_module_buffer}\n"
            f"  num_decoding_module_buffer: {self.num_decoding_module_buffer}\n"
            f"  num_k_buffer: {self.num_k_buffer}\n"
            f"  num_v_buffer: {self.num_v_buffer}\n"
            f"  kv_buffer_num_tokens: {self.kv_buffer_num_tokens}\n"
            f"  module_shapes: {self.module_shapes}\n"
            f"  weight_dtypes: {self.weight_dtypes}\n"
            f"  tensor_dtypes: {self.tensor_dtypes}"
        )


# KV storage configuration section
@dataclass
class KVStorageConfig:
    num_host_slots: int = 0
    reserved_length: int = 0
    slot_byte_size: int = 0
    storage_byte_size: int = 0


# Expert parallelism configuration section
@dataclass
class EPConfig:
    enable: bool = False
    num_local_expert_per_layer: int = 0
    enable_offloading: bool = False  # Enable EP with offloading mode
    offloading_ratio: float = 0.0    # Ratio of experts per layer to offload (0.0-1.0)

    def __str__(self):
        return (
            f"EPConfig:\n"
            f"  enable: {self.enable}\n"
            f"  num_local_expert_per_layer: {self.num_local_expert_per_layer}\n"
            f"  enable_offloading: {self.enable_offloading}\n"
            f"  offloading_ratio: {self.offloading_ratio}"
        )

@dataclass
class HostPagedKVConfig:
    shm_name: str = ""  # Name of the shared memory segment.
    total_byte_size: int = 0 # Total byte size of the shared memory need to be allocated by the host paged kv manager instance.
    num_layers: int = 0
    num_pages_per_layer: int = 0
    page_size: int = 64  # Number of tokens per page. 
    num_k_heads: int = 0
    k_head_dim: int = 0
    num_v_heads: int = 0 # Zero for MLA.
    v_head_dim: int = 0
    kv_dtype: str = "bfloat16" # "bfloat16 or float8_e4m3fn"
    # Arrangement of one K page: "contiguous_aos" (token-major records) or
    # "page_split_fp8_scale" (e4m3 K bytes then one fp32 scale per token,
    # the layout deep_gemm.fp8_paged_mqa_logits reads). k_head_dim carries
    # TOTAL bytes per token in the page-split format.
    page_format: str = "contiguous_aos"
    bytes_per_token: int = 0  # Resolved primary KV bytes per layer.
    logical_to_physical_layer: tuple[int, ...] | None = None
    storage_dtype: str | None = None  # Tensor dtype for mixed-type token records.
    k_format: str | None = None  # Format tag included in the host fingerprint.
    prefill_pool_dtype: str | None = None  # Compute pool dtype when different from storage.

@dataclass
class DevicePagedKVConfig:
    num_layers: int = 0
    num_pages_per_layer: int = 0
    page_size: int = 64  # Number of tokens per page. 
    num_k_heads: int = 0
    k_head_dim: int = 0
    num_v_heads: int = 0 # Zero for MLA.
    v_head_dim: int = 0
    kv_dtype: str = "bfloat16" # "bfloat16 or float8_e4m3fn"


# Main engine configuration class
@dataclass
class EngineConfig:
    Basic_Config: BasicConfig = field(default_factory=BasicConfig)
    Module_Batching_Config: ModuleBatchingConfig = field(default_factory=ModuleBatchingConfig)
    GPU_Buffer_Config: GPUBufferConfig = field(default_factory=GPUBufferConfig)
    KV_Storage_Config: KVStorageConfig = field(default_factory=KVStorageConfig)
    EP_Config: EPConfig = field(default_factory=EPConfig)
    Host_Paged_KV_Config: HostPagedKVConfig = field(default_factory=HostPagedKVConfig)
    Device_Paged_KV_Config: DevicePagedKVConfig = field(default_factory=DevicePagedKVConfig)

    def __str__(self) -> str:
        sections = [
            f"Module_Batching_Config:\n{self.Module_Batching_Config}",
            f"Basic_Config:\n{self.Basic_Config}",
            f"GPU_Buffer_Config:\n{self.GPU_Buffer_Config}",
            # f"KV_Storage_Config:\n{self.KV_Storage_Config}",
            f"EP_Config:\n{self.EP_Config}"
        ]
        return "EngineConfig:\n  " + "\n  ".join(sections)


class ModelConfig:
    def __init__(self):
        self.model_type = None
        self.num_hidden_layers = None
        self.num_local_experts = None
        self.num_attention_heads = None
        self.num_key_value_heads = None
        self.hidden_size = None
        self.intermediate_size = None
        self.head_dim = None

    def __str__(self):
        return f"""ModelConfig:
			model_type: {self.model_type}
			num_hidden_layers: {self.num_hidden_layers}
			num_local_experts: {self.num_local_experts}
			num_attention_heads: {self.num_attention_heads}
			num_key_value_heads: {self.num_key_value_heads}
			hidden_size: {self.hidden_size}
			intermediate_size: {self.intermediate_size}
			head_dim: {self.head_dim}"""
