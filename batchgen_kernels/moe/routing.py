"""Build TRT-LLM expert routing tables in caller-owned CUDA buffers."""

from functools import lru_cache

import torch

from batchgen_kernels import load_extension


@lru_cache(maxsize=1)
def _get_ext():
    return load_extension("batchgen_kernels.moe._C_routing")


def has_build_trtllm_moe_routing_metadata_pdl() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        ext = _get_ext()
    except ModuleNotFoundError as exc:
        if exc.name == "batchgen_kernels.moe._C_routing":
            return False
        raise
    return hasattr(ext, "build_trtllm_moe_routing_metadata_pdl")


def build_trtllm_moe_routing_metadata_pdl_cuda(
    topk_indices, topk_weights, slot, *, local_expert_offset, num_local_experts,
    num_experts=None, tile_tokens=None,
):
    """Fill a FlashInfer routing slot (or mapping with the same field names)."""
    def field(name):
        return slot[name] if isinstance(slot, dict) else getattr(slot, name)

    counts = field("num_tokens_per_expert")
    _get_ext().build_trtllm_moe_routing_metadata_pdl(
        topk_indices, topk_weights, field("expert_weights"),
        field("expanded_idx_to_permuted_idx"), field("permuted_idx_to_token_idx"),
        field("cta_idx_xy_to_batch_idx"), field("cta_idx_xy_to_mn_limit"),
        counts, field("num_non_exiting_ctas"), field("total_num_padded_tokens"),
        counts.numel() if num_experts is None else int(num_experts),
        int(local_expert_offset), int(num_local_experts),
        int(field("tile_n") if tile_tokens is None else tile_tokens),
    )
