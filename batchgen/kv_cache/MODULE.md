# GPU page-table capacity

Serving supplies the resolved deployment `max_model_len` on `BasicConfig` and
`GPUPagedKVConfig`. `KVCacheManager.apply_page_table_capacity` sets each region's
row width to `ceil(max_model_len / page_size_tokens)`. Prompt length, completion
budget, prepack hints and pool page count do not determine the row width.

Standalone managers can still supply an explicit
`cuda_graph_max_pages_per_sequence`; the default standalone capacity is fixed
and does not change with batch hints. The serving path always supplies
`max_model_len`, including eager decode.

Speculative DSA reads `get_layer_kv_with_scoring_page_table`: active slots
over the same fixed-capacity backing used by graphs. It never sizes the
scoring table from the allocated prefix. Allocation changes invalidate this
view until `rebuild_page_table` publishes the new slot order and page IDs;
`clear_page_table` publishes an empty batch. Per-row cache lengths continue
to bound visibility, and missing fixed capacity fails before scoring.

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

# Multi-token decode storage

`GPUPagedKVCacheManager.update_layer_decode_tokens` accepts contiguous
`[B, S, H, D]` keys and optional values, with `S >= 1`. Slots `[B]`, absolute
starts `[B]` (or pre-expanded indices `[B*S]`), and optional valid widths `[B]`
stay on the cache device. Widths select each row's accepted write prefix;
alternatively, the scalar `num_valid_tokens` selects a prefix of the flattened
batch. These two masks are mutually exclusive. All negative slots and masked
tail positions become `-1` before dispatch. Invalid metadata raises before
dispatch; device-value assertions report asynchronously on CUDA. The caller
must reserve every active page before writing.

`prepare_decode_token_write_plan` builds a `DecodeTokenWritePlan` from the
slot/position/mask tensors and `(batch, width, page_size_tokens)`. Passing it as
`prepared_write_plan` shares addressing and device assertions across layers;
source identity or version changes reject a stale explicit plan. The original
API automatically caches one plan per manager outside CUDA graph capture,
using held tensor references and version counters for the page table and all
index tensors. Page-table rebuild, reset and release discard the cached plan.
Capture always recomputes automatic metadata so graph replay includes its
producers. Explicit capture users must prepare the plan inside capture.

Page-table and slot producers retain version counters even in inference mode.
Unversioned externally supplied tensors disable automatic reuse with a warning;
explicit plans for those tensors require caller-owned, step-scoped immutability.
Layer-specific KV and scale shape/dtype checks still run on every write.

Single-token and multi-token writes share `_write_decode_tokens` and the
existing fused page-table kernel. The new path has no host readback. BF16
storage keeps its dtype. Page-split FP8 accepts e4m3 keys (or their uint8 byte
carrier) `[B, S, 1, D]` and
FP32 `scale_tensor` `[B, S]` or `[B, S, 1]`; byte views preserve the cache page
stride and place scales after the page's complete K region. No quantization
or dtype conversion occurs. `DualKVCacheCoordinator` exposes explicit
`update_primary_decode_tokens` and `update_auxiliary_decode_tokens` methods,
so each pool uses its own page table and logical layer map. The legacy
single-token signature cannot carry scales and rejects page-split input;
use the new API with S=1 for that layout. Sliding-window and compressed-ratio
GPU managers reject raw multi-token ranges in their position-mapped parent,
pending an explicit retention/emission map.

The native `async_append_decode_kv_to_host_variable_count_batched_kernel`
accepts `(layer, K, V)` entries or `(layer, K, V, scales)` entries, plus CPU
`sequence_ids`, `raw_start_positions` and `token_counts`. All entries have
the same positive width S; each count is in `[0, S]`. A zero count emits no
copies and needs no live sequence pages. Page chunks contain only accepted
tokens. K, V and scales from every layer share one UVA launch using pinned
source pointers, destination pointers and per-copy byte counts. Both native
batched APIs share this implementation. The task owns sources and descriptors
until completion; an event recorded on the issuing thread orders the copy
stream after its producer.

`dual_host_kv_coordinator.async_append_decode_kv_to_host_variable_count_batched_kernel`
validates CPU list/tuple metadata and tensor metadata before calling the native
method. It never converts GPU acceptance counts to CPU or falls back to another
append API. The coordinator's explicit `_dual` method validates both pools
before enqueue, launches once per pool, and drains then poisons a partial launch
failure. Full-context and layer-mapped host views support this API. Sliding
window and compressed-ratio host views reject it explicitly: raw ranges need
their own retention/emission mapping and must not inherit full-context writes.
