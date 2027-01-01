"""Single-node layout validation and model-owned memory identities for HY4 Flash."""
from dataclasses import dataclass
import torch

from batchgen.config.config import EngineConfig, ModelConfig, prefill_token_cap_for_mode
from .native import PublishedWeights, initialize_engine

from batchgen.contracts.parallel_declaration import (
    ModuleParallelism, PhaseLayout, ServerLayout, UnsupportedLayoutError,
    PHASE_PREFILL, PHASE_DECODE, RESIDENCY_RESIDENT, RESIDENCY_STREAMED,
    SCHEME_DP, SCHEME_EP, SCHEME_TP,
)
from .config import load_serving_config
from .hy_v4_flash_publication import text_schema, vision_schema
from .weight_map import DSA
from .serving_arch import device_arch, layout_arch
from .serving_attn import _PREFILL_ATTN_TILE_ROWS, kv_storage_layout
from .serving_compressed_indexer import SCORE_QUERY_ROWS
from .serving_moe import EXPERT_CHUNK_ROWS


def plan_layout(args):
    return _plan_layout(args)[1]


def _plan_layout(args):
    arch = layout_arch(args)
    world = args.world_size
    if (type(world) is not int or world not in (1, 2, 4, 8) or getattr(args, "nnodes", 1) != 1
            or getattr(args, "distributed_weight_config", None)):
        raise UnsupportedLayoutError(f"hy_v4_flash single-node layout refuses world_size={world}, "
                                     f"nnodes={getattr(args, 'nnodes', 1)}")
    mode = getattr(args, "prefill_moe_mode", None)
    mode = "streamed" if mode is None else mode
    if mode not in ("streamed", "resident_ep"):
        raise UnsupportedLayoutError(f"hy_v4_flash prefill_moe_mode={mode!r}")
    if getattr(args, "enable_ep_with_offloading", False) or getattr(args, "ep_offloading_ratio", 0):
        raise UnsupportedLayoutError("hy_v4_flash decode_moe requires resident EP")
    phases = []
    prefill_tp_arg = getattr(args, "prefill_attention_tp", None)
    decode_tp_arg = getattr(args, "decode_attention_tp", None)
    prefill_default = decode_tp_arg if (mode == "resident_ep" and decode_tp_arg is not None) else 1
    decode_default = (prefill_tp_arg if prefill_tp_arg is not None else 1) if mode == "resident_ep" else world
    for phase, default_tp in ((PHASE_PREFILL, prefill_default), (PHASE_DECODE, decode_default)):
        tp = getattr(args, phase + "_attention_tp", None)
        tp = default_tp if tp is None else tp
        if type(tp) is not int or tp not in (1, 2, 4, 8) or world % tp:
            raise UnsupportedLayoutError(f"hy_v4_flash {phase}_attention_tp={tp}, world_size={world}")
        streamed = phase == PHASE_PREFILL and mode == "streamed"
        ep = 1 if streamed else world
        requested_ep = getattr(args, phase + "_moe_ep", None)
        if requested_ep is not None and requested_ep != ep:
            raise UnsupportedLayoutError(f"hy_v4_flash {phase}_moe_ep={requested_ep}, required {ep}")
        attn = ModuleParallelism(SCHEME_TP if tp > 1 else SCHEME_DP, RESIDENCY_RESIDENT, group_size=tp)
        moe = ModuleParallelism(SCHEME_DP if streamed else SCHEME_EP,
                                RESIDENCY_STREAMED if streamed else RESIDENCY_RESIDENT, group_size=ep)
        phases.append(PhaseLayout(phase, attn, moe, world))
    if mode == "resident_ep" and phases[0].attention.group_size != phases[1].attention.group_size:
        raise UnsupportedLayoutError(
            "hy_v4_flash resident_ep prefill requires matching prefill_attention_tp and decode_attention_tp "
            f"(got prefill={phases[0].attention.group_size}, decode={phases[1].attention.group_size})"
        )
    return arch, ServerLayout(*phases)


@dataclass(frozen=True)
class CacheBytes:
    latent_kv: int
    pooled_index: int
    index_ring: int
    raw_history: int
    mrope_delta: int


def cache_bytes(config, *, kv_pages, page_tokens, index_pages, slots, kv_dtype="bfloat16"):
    """Physical capacity, including page padding. Each index page holds 64 complete groups."""
    if min(kv_pages, index_pages, slots) < 0 or page_tokens <= 0:
        raise ValueError("Invalid HY4 Flash cache dimensions")
    layers = len(config.layer_types)
    dsa = config.layer_types.count(DSA)
    width, dtype = kv_storage_layout(config, kv_dtype)
    row_bytes = width * dtype.itemsize
    return CacheBytes(layers * kv_pages * page_tokens * row_bytes,
                      dsa * index_pages * 64 * (config.index_head_dim + 4),
                      dsa * slots * 4 * (config.index_head_dim + 3) * 4, slots * 2 * 8, slots * 4)


def hy4_flash_prefill_prefix_pool_workspace_bytes(
    rich, prefill_attn_tp, prefill_moe_ep, quantization, max_chunk_tokens
):
    """Balanced-dispatch tensor budget plus the HY4 native-library reservation.

    max_chunk_tokens is the number of packed query rows on one attention group.
    The dense and outer latent projections are replicated. Only head projections
    and the Engram gather/input columns are sharded by attention TP.
    """
    t, tp, ep = max_chunk_tokens, prefill_attn_tp, prefill_moe_ep
    if (type(t) is not int or t < 1 or type(tp) is not int or tp not in (1, 2, 4, 8)
            or type(ep) is not int or ep not in (1, 2, 4, 8)
            or quantization not in ("bf16", "fp8") or quantization != rich.quantization):
        raise ValueError(f"Invalid Flash workspace layout: tokens={t}, TP={tp}, EP={ep}, {quantization=}")
    h, c = rich.hidden_size, rich.hc_mult
    latent, inner = rich.routed_expert_hidden_size, rich.moe_intermediate_size
    bf, fp, gi = 2, 4, 1 << 30

    def quant(rows, width):
        return rows * (width + ((width + 127) // 128) * fp) if quantization == "fp8" else 0

    carrier = t * (c * h * bf + h * bf + c * fp)
    dense = t * max(rich.intermediate_size * (fp + bf), (rich.intermediate_size + h) * bf)
    def mla(heads):
        n = heads // tp
        tile = min(t, _PREFILL_ATTN_TILE_ROWS)
        qdim, vdim = rich.qk_head_dim, rich.v_head_dim
        proj_phase = (t * bf * (rich.q_lora_rank + rich.compressed_kv_dim + n * qdim)
                      + max(quant(t, rich.q_lora_rank), quant(t, h)))
        attn_phase = (t * bf * (h + n * (qdim + rich.qk_rope_head_dim))
                      + tile * bf * (n * (2 * rich.kv_lora_rank) + h)
                      + max(tile * bf * n * vdim, quant(tile, n * vdim)))
        return max(proj_phase, attn_phase)

    d = rich.index_head_dim
    ratio = rich.compressed_indexer["compress_ratio"]
    pooled = (t + ratio - 1) // ratio
    pooling = t * d * bf + pooled * (ratio * d * fp * 3 + d + fp)
    transform = t * rich.index_n_heads * (d * (bf + 3 * fp + 1) + fp)
    max_groups = ((rich.max_position_embeddings + ratio*64 - 1) // (ratio*64)) * 64
    query_tile = min(t, SCORE_QUERY_ROWS)
    # Gathered keys/scales for one prefix; FP32 logits and their causal
    # masked copy; int32 selected rows retained for every query in the chunk.
    scoring = (max_groups * (d + fp) + 2 * query_tile * max_groups * fp
               + t * rich.index_topk * 4)
    dsa = mla(rich.num_attention_heads) + max(pooling, transform, scoring)
    swa = mla(rich.swa_num_attention_heads) + t * rich.sliding_window * 4
    n = (t + tp - 1) // tp
    # The EP collective imports one padded TP shard per rank; unpack_router_tokens
    # returns a zero-copy token view into recv, so recv's storage stays live across
    # chunked routed_shard alongside unpacked metadata and BF16 local weight masks.
    global_rows = ep * n
    shared = (n * (rich.n_shared_experts * inner * (fp + bf) + h * bf)
              + max(quant(n, h), quant(n, inner)))
    gate = n * rich.n_routed_experts * fp
    unpack_peak = global_rows * (2 * latent * bf + 2 * rich.num_experts_per_tok * (4 + fp))
    # The grouped backend reserves all route slots of its current tile,
    # including nonlocal IDs, irrespective of how evenly experts are used.
    slots = min(global_rows, EXPERT_CHUNK_ROWS) * rich.num_experts_per_tok
    routed_meta = 21 if quantization == "bf16" else 16
    routed_live = global_rows * (2 * latent * bf + rich.num_experts_per_tok * routed_meta)
    if quantization == "fp8":
        local_experts = rich.n_routed_experts // ep
        rows = ((slots + (local_experts+1)*127 + 127) // 128) * 128
        # Both BF16 halves and the two clamped FP32 operands, SiLU and
        # multiplication result coexist in clamped_swiglu.
        grouped = max(rows * inner * (2*bf + 4*fp),
                      rows * (inner + latent) * bf + quant(rows, inner),
                      slots * latent * (bf + fp))
    else:
        grouped = slots * max(inner * (2*bf + fp), (inner + latent) * bf)
    moe = gate + shared + max(unpack_peak, routed_live + grouped)
    heads = (rich.engram["max_ngram_size"] - 1) * rich.engram["n_head_per_ngram"]
    head_dim = rich.engram["n_embed_per_ngram"] // rich.engram["n_head_per_ngram"]
    engram = t * (heads * 4 + heads // tp * head_dim * bf + (c + 1) * h * bf
                  + c * h * bf + h * fp)
    # Reserve 25% PyTorch caching-allocator segment headroom on top of peak live
    # tensors plus the explicit 2 GiB HY4 cuBLAS / FA3 / DeepGEMM reservation.
    peak_tensors = carrier + max(dense, dsa, swa, moe, engram)
    total = peak_tensors + peak_tensors // 4 + 2 * gi
    return ((total + gi - 1) // gi) * gi


_ATTN_SHARDED_PREFIXES = (
    "q_b_proj.", "kv_b_proj.", "linear_gate.", "o_proj.", "learnable_sink_param",
)


def resident_gpu_weight_bytes(schema, tp: int, ep: int) -> int:
    """Checkpoint tensors materialized per rank, excluding the host Engram tables."""
    experts = 0
    sharded = 0
    other = 0
    for name, entry in schema.items():
        if name.endswith(".multi_head_embedding.embedding.weight"):
            continue
        # Both BlockFP8Linear and FlashPhase._expert expand BF16 scales to FP32.
        size = entry.byte_size * (2 if name.endswith("_scale_inv") else 1)
        if name.startswith("vit."):
            other += size
        elif ".mlp.experts." in name:
            experts += size
        elif (".self_attn." in name
              and name.split(".self_attn.", 1)[1].startswith(_ATTN_SHARDED_PREFIXES)):
            sharded += size
        elif (".engram_layer." in name
              and (".key_projs." in name or ".value_proj." in name)
              and name.endswith(".weight")):
            sharded += size
        else:
            other += size
    return other + sharded // tp + experts // ep


def resident_ep_prefill_token_cap_for_device(
    rich, schema, prefill_layout, *, default_cap: int,
    device_total_bytes: int, gpu_memory_frac: float,
) -> int:
    """Return a tighter resident-EP prefill micro-batch cap when default_cap overflows GPU HBM.

    Returns 0 when default_cap fits (no override needed), or the largest power-of-2
    cap <= default_cap whose resident weights + K3 prefill workspace fit inside
    int(device_total_bytes * gpu_memory_frac).
    """
    if not 0 < gpu_memory_frac <= 1:
        raise ValueError(f"hy_v4_flash requires 0 < gpu_memory_frac <= 1, got {gpu_memory_frac}")
    tp = prefill_layout.attention.group_size
    ep = prefill_layout.moe.group_size
    budget = int(device_total_bytes * gpu_memory_frac) - resident_gpu_weight_bytes(schema, tp, ep)
    cap = default_cap
    while cap >= 8_192:
        ws = hy4_flash_prefill_prefix_pool_workspace_bytes(rich, tp, ep, rich.quantization, cap)
        if ws <= budget:
            return 0 if cap == default_cap else cap
        cap //= 2
    raise ValueError(
        f"hy_v4_flash resident_ep prefill cannot fit the minimum 8192-token workspace "
        f"with {budget} bytes available after resident weights"
    )


def _device_total_memory_bytes(device_index: int) -> int:
    count = torch.cuda.device_count()
    if not 0 <= device_index < count:
        raise ValueError(f"hy_v4_flash CUDA device {device_index} unavailable ({count} visible)")
    return int(torch.cuda.get_device_properties(device_index).total_memory)


class HyV4FlashInitializer:
    def __init__(self, input_arguments):
        if input_arguments is None:
            raise NotImplementedError("hy_v4_flash requires a checkpoint and single-node layout")
        arch, self.server_layout = _plan_layout(input_arguments)
        kv_dtype = getattr(input_arguments, "kv_dtype", "bfloat16")
        if getattr(input_arguments, "debug_num_layers", None) is not None:
            raise ValueError("hy_v4_flash does not support layer truncation")
        self.loaded_model_config = load_serving_config(input_arguments.cache_dir)
        self.args = input_arguments
        rich = self.loaded_model_config
        row_width, storage_dtype = kv_storage_layout(rich, kv_dtype)
        self.load_dfly = getattr(input_arguments, "load_dfly", False)
        if self.load_dfly and storage_dtype not in (torch.bfloat16, torch.uint8):
            raise ValueError("Flash DFly requires BF16 or fp8_ds_mla KV")
        self.model_config = ModelConfig()
        for name in ("model_type", "num_hidden_layers", "num_local_experts", "num_attention_heads",
                     "num_key_value_heads", "hidden_size", "intermediate_size", "compressed_kv_dim",
                     "first_k_dense_replace", "index_topk", "index_head_dim"):
            setattr(self.model_config, name, getattr(rich, name))
        self.model_config.head_dim = rich.qk_head_dim
        self.engine_config = EngineConfig()
        basic = self.engine_config.Basic_Config
        basic.server_layout = self.server_layout
        basic.gpu_arch = arch
        # The worker applies graph policy after adopting the adapter.
        basic.enable_cuda_graphs = False
        basic.cuda_graph_max_bucket_size = getattr(input_arguments, "cuda_graph_max_bucket_size", 128)
        basic.cuda_graph_num_buckets = getattr(input_arguments, "cuda_graph_num_buckets", 16)
        basic.rank = getattr(input_arguments, "rank", 0)
        basic.world_size = input_arguments.world_size
        basic.device = getattr(input_arguments, "device", 0)
        basic.module_types = []  # FlashPhase owns the expert copy-stream double buffer.
        basic.set_max_prompt_length(getattr(input_arguments, "max_prompt_length", None))
        basic.max_decoding_length = getattr(input_arguments, "max_decoding_length", None)
        basic.prefill_moe_mode = ("streamed" if self.server_layout.prefill.moe.residency == RESIDENCY_STREAMED
                                  else "resident_ep")
        basic.weight_dtype = basic.attention_dtype = basic.activation_dtype = "bfloat16"
        basic.activation_dtype_torch = basic.weight_dtype_torch = torch.bfloat16
        basic.kv_dtype = "bfloat16" if kv_dtype == "bf16" else kv_dtype
        basic.kv_dtype_torch = storage_dtype
        schema = text_schema(self.loaded_model_config)
        batching = self.engine_config.Module_Batching_Config
        if basic.prefill_moe_mode == "resident_ep":
            batching.resident_ep_prefill_token_cap = resident_ep_prefill_token_cap_for_device(
                rich, schema | vision_schema(rich), self.server_layout.prefill,
                default_cap=batching.prefill_micro_batch_token_cap,
                device_total_bytes=_device_total_memory_bytes(basic.device),
                gpu_memory_frac=float(input_arguments.gpu_memory_frac),
            )
        batching.prefill_prefix_pool_workspace_bytes = hy4_flash_prefill_prefix_pool_workspace_bytes(
            rich, self.server_layout.prefill.attention.group_size,
            self.server_layout.prefill.moe.group_size, rich.quantization,
            prefill_token_cap_for_mode(batching, basic.prefill_moe_mode),
        )
        self.engine_config.EP_Config.enable = True
        self.engine_config.EP_Config.num_local_expert_per_layer = (
            rich.n_routed_experts // self.server_layout.decode.moe.group_size
        )
        for kv in (self.engine_config.Host_Paged_KV_Config, self.engine_config.Device_Paged_KV_Config):
            kv.num_layers, kv.num_k_heads, kv.k_head_dim = rich.num_hidden_layers, 1, row_width
            kv.kv_dtype = str(storage_dtype).removeprefix("torch.")
        buffers = self.engine_config.GPU_Buffer_Config
        buffers.num_prefill_module_buffer = {}
        buffers.num_decoding_module_buffer = {}
        self.engram_table_bytes = sum(v.byte_size for n, v in schema.items()
                                      if n.endswith(".multi_head_embedding.embedding.weight"))
        self.transformer_bytes = sum(v.byte_size for v in schema.values()) - self.engram_table_bytes

    def get_server_layout(self):
        return self.server_layout

    def Init(self, weights_storage):
        core = None
        skeleton = getattr(self.args, "skeleton_state_dict", None)
        if weights_storage is None and (skeleton is not None or getattr(self.args, "shm_name", None)):
            raise ValueError("hy_v4_flash native publication requires attached weights_storage")
        if weights_storage is not None:
            if skeleton is None:
                raise ValueError("hy_v4_flash requires the published skeleton_state_dict")
            basic = self.engine_config.Basic_Config
            basic.device_torch = torch.device("cuda", basic.device)
            actual = device_arch(basic.device_torch)
            if basic.gpu_arch != actual:
                raise UnsupportedLayoutError(
                    f"hy_v4_flash planned gpu_arch={basic.gpu_arch}, device reports {actual}"
                )
            torch.cuda.set_device(basic.device_torch)
            self.loaded_model_config.parameter_server = PublishedWeights(
                weights_storage, skeleton, dfly_config=self.loaded_model_config if self.load_dfly else None)
            core = initialize_engine(self.engine_config, self.model_config, weights_storage)
        return core, self.engine_config, self.model_config, self.loaded_model_config

    def get_cuda_graph_adapter(self):
        from .decode_cuda_graph import HyV4FlashCudaGraphAdapter
        return HyV4FlashCudaGraphAdapter()
