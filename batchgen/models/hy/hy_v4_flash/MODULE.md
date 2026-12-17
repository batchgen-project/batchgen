# HY4-Flash text serving

This package registers `hy_v4_flash` (`HYV4FlashForCausalLM`). It maps checkpoint
tensors to worker weights, builds the prefill and decode phases, and manages
the model-specific state that accompanies paged MLA keys and values.

## Checkpoint and cache

`config.py` validates the released text stack (`num_hidden_layers=42`,
`hidden_size=3072`). Both attention types use multi-head latent attention
(MLA) with a 512-element latent and 64 rotary dimensions. The 12 sparse
attention (DSA) layers use a compressed indexer over groups of four tokens.
The other 30 layers use sliding-window attention (SWA) with a 512-token
window. Engram lookups run at layer indices 2, 12, 22 and 32.

The first layer has a dense feed-forward block. Each subsequent layer routes
each token to 16 of 512 experts (`num_experts_per_tok`, `n_routed_experts`)
and uses one shared expert (`n_shared_experts=1`).

`weight_map.py` audits the checkpoint, including the five native DFly draft
layers and the 27-layer vision transformer. Both groups are deferred.
Requesting their tensors for execution raises `NotImplementedError`. This
package serves text without a DFly speculator or vision encoder.

`weights.py` handles `bfloat16` and block-FP8 checkpoints. Quantized matrices
use `float8_e4m3fn` with one BF16 inverse scale per 128 × 128 block and
dynamic activation quantization. The MLA cache stays in BF16 for either
checkpoint. The initializer accepts `bfloat16` and `bf16` for the cache
and rejects other values, including `fp8_ds_mla`. In `host_prefix.py`,
the primary host KV page IDs also identify the corresponding Flash side state.

## Single-node layouts

`plan_layout` in `hy_v4_flash_initializer.py` requires Hopper (`sm90` /
`sm90a`) and a world size of 1, 2, 4 or 8. The server detects `sm100` and
`sm103` as `blackwell`. The planner raises `UnsupportedLayoutError` with
the supplied architecture family and the Hopper requirement. Automatic
architecture detection rejects `sm120` as unsupported compute capability
12.0 before layout resolution.

`HyV4FlashParallelStrategyManager.SUPPORTED_LAYOUTS` declares resident
attention for both phases. A group size of one selects data parallelism
(DP). Larger tensor-parallel (TP) groups must divide the world size.

- By default, prefill uses DP attention and streams experts independently
  on each rank. Decode defaults to a world-sized attention group and resident expert
  parallelism (EP) across all ranks.
- With `resident_ep` prefill, both phases use resident EP across all ranks
  and must have equal attention group sizes. Either phase can supply the
  group size. If both omit it, attention defaults to DP.

## Dependencies and change scope

Keep Flash checkpoint conversion, publication, tokenizer assets, layer
implementations, layout validation and decode graph bindings here. The
package imports `batchgen.models.hy.hy_v4` for the tokenizer base class,
weight and publication helpers, attention and routing routines, and worker
diagnostics. Changes to those interfaces affect both variants.

Shared configuration, phase declarations, worker scheduling and graph
management belong in the corresponding BatchGen core packages. Keep reusable
model wrappers in `batchgen.models.wrappers` and operator dispatch in
`batchgen.ops`. Device kernels belong in the standalone `batchgen_kernels`
package. Keep imports one-way from BatchGen into that package.
