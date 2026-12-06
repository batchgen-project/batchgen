# GPU page-table capacity

Serving supplies the resolved deployment `max_model_len` on `BasicConfig` and
`GPUPagedKVConfig`. `KVCacheManager.apply_page_table_capacity` sets each region's
row width to `ceil(max_model_len / page_size_tokens)`. Prompt length, completion
budget, prepack hints and pool page count do not determine the row width.

Standalone managers can still supply an explicit
`cuda_graph_max_pages_per_sequence`; the default standalone capacity is fixed
and does not change with batch hints. The serving path always supplies
`max_model_len`, including eager decode.

GLM graph scoring and its kernel prewarm consume this same deployment length.
The existing graph-static-memory policy can cap the captured span; longer
legal sequences use the existing eager fallback without changing the advertised
deployment limit.

See [the server contract](../server/MODULE.md) for startup resource verification,
auto-fit, diagnostics, and the pool-budget input.

# KV Cache Change-Routing Table

Every module under `batchgen/kv_cache/` (layer L5) is model-agnostic. Model-specific
KV profile declarations and multi-component model coordinators live under
`batchgen/models/` (layer L4) and consume L5 primitives downward.

| Change / Concern | Owning Module | Layer |
|------------------|---------------|-------|
| Pure KV profile contracts & immutable `HostKVCatalog` validation | `batchgen/contracts/kv_profile.py` | X |
| Model-family primary + auxiliary (DSA indexer) KV profile declarations | `batchgen/models/kv_profiles.py` | L4 |
| Generic `HostPagedKVConfig`, worker view, and `GPUPagedKVConfig` builders | `batchgen/kv_cache/host_kv_mananger_config.py` | L5 |
| Generic GPU paged KV pool, page tables, and bulk host/GPU transfers | `batchgen/kv_cache/gpu_paged_kv_manager.py` | L5 |
| Generic primary + auxiliary dual GPU/Host KV coordinators | `batchgen/kv_cache/dual_kv_cache_coordinator.py`, `batchgen/kv_cache/dual_host_kv_coordinator.py` | L5 |
| Generic sliding-window, position-mapped, compressed-ratio, and recurrent state managers | `batchgen/kv_cache/swa_gpu_paged_kv_manager.py`, `batchgen/kv_cache/position_mapped_gpu_paged_kv_manager.py`, `batchgen/kv_cache/compressed_ratio_gpu_paged_kv_manager.py`, `batchgen/kv_cache/compressed_state_gpu_manager.py`, `batchgen/kv_cache/kda_state_gpu_manager.py` | L5 |
| Shared layer-mapping resolution and validation helpers | `batchgen/kv_cache/coordinator_utils.py` | L5 |
| Kimi-Linear complementary MLA + KDA hybrid coordinator | `batchgen/models/moonshotai/kimi_linear/kv_coordinator.py` | L4 |
| DeepSeek-V4 multi-rate component coordinator | `batchgen/models/deepseek/deepseekv4_flash/kv_coordinator.py` | L4 |

