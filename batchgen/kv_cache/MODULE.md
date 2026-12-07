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

The profile schema and immutable host catalog live in `batchgen/contracts/kv_profile.py`.
Family profiles live in `batchgen/models/kv_profiles.py`. Kimi-Linear composes MLA
and KDA in `batchgen/models/moonshotai/kimi_linear/kv_coordinator.py`. DeepSeek-V4
combines multiple rates in `batchgen/models/deepseek/deepseekv4_flash/kv_coordinator.py`.

| Change / Concern | Owning Module | Lifetime |
|------------------|---------------|----------|
| Compressed and sliding-window KV manager exports | `batchgen/kv_cache/__init__.py` | `stateless` |
| GPU kernels for compressed-ratio paged KV cache writes and reads | `batchgen/kv_cache/compressed_ratio_gpu_kv_kernels.py` | `stateless` |
| GPU paged KV cache manager for compressed-ratio attention layers | `batchgen/kv_cache/compressed_ratio_gpu_paged_kv_manager.py` | `phase` |
| GPU state manager for compressed recurrent/compressor KV states | `batchgen/kv_cache/compressed_state_gpu_manager.py` | `phase` |
| Layer-mapping resolution and validation across KV coordinators | `batchgen/kv_cache/coordinator_utils.py` | `stateless` |
| Dual host-KV coordinator pairing primary and auxiliary paged host pools | `batchgen/kv_cache/dual_host_kv_coordinator.py` | `process` |
| Dual GPU paged KV coordinator pairing primary and auxiliary GPU pools | `batchgen/kv_cache/dual_kv_cache_coordinator.py` | `phase` |
| Re-export facade for generic paged GPU KV cache Triton kernels | `batchgen/kv_cache/gpu_kv_kernels.py` | `stateless` |
| GPU paged KV pool allocator, CUDA-graph page-table manager, and bulk host/GPU transfer engine | `batchgen/kv_cache/gpu_paged_kv_manager.py` | `phase` |
| Format one-line host-KV region health summaries for decode heartbeats | `batchgen/kv_cache/host_kv_health.py` | `stateless` |
| Build `HostPagedKVConfig`, worker views, and `GPUPagedKVConfig` from validated `HostKVModelProfile` entries | `batchgen/kv_cache/host_kv_mananger_config.py` | `stateless` |
| GPU slot pool manager for per-sequence KDA recurrent attention states | `batchgen/kv_cache/kda_state_gpu_manager.py` | `phase` |
| GPU paged KV manager with explicit logical-to-physical position mapping | `batchgen/kv_cache/position_mapped_gpu_paged_kv_manager.py` | `phase` |
| Sliding-window attention (SWA) GPU paged KV cache manager | `batchgen/kv_cache/swa_gpu_paged_kv_manager.py` | `phase` |

# Decode scheduling capacity reads

`GPUPagedKVCacheManager.free_page_count_fast()` reads the CPU free-stack size.
`DualKVCacheCoordinator.free_page_count_fast()` returns the smaller free count
of its independent primary and auxiliary pools without a mirror assertion or
any device synchronization. `get_stats()` retains its diagnostic mirror check.

`GPUPagedKVCacheManager.count_exclusive_gpu_pages(seq_id)` counts only pages
whose CPU reference count is one, including keyed pages with a sole remaining
owner. Shared pages do not provide eviction credit until the final owner is
removed. Unknown rows and missing live references fail loudly.
