# HY4-Flash serving (`hy_v4_flash`)

This package registers `hy_v4_flash` (`HYV4FlashForCausalLM`). It maps checkpoint
tensors to worker weights, builds the prefill and decode phases, integrates the
27-layer vision encoder and native 5-layer DFly speculator, and manages the
model-specific state that accompanies paged MLA keys and values.

## Checkpoint, multimodality, speculation, and cache

`config.py` validates the released 42-layer stack (`num_hidden_layers=42`,
`hidden_size=3072`). Both attention types use multi-head latent attention
(MLA) with a 512-element latent and 64 rotary dimensions. The 12 sparse
attention (DSA) layers use a compressed indexer over groups of four tokens.
The other 30 layers use sliding-window attention (SWA) with a 512-token
window. Engram lookups run at layer indices 2, 12, 22 and 32.

The first layer has a dense feed-forward block. Each subsequent layer routes
each token to 16 of 512 experts (`num_experts_per_tok`, `n_routed_experts`)
and uses one shared expert (`n_shared_experts=1`).

- **Vision encoder (image multimodal)**: `weight_map.py` and `vision.py` load
  the 27-layer BF16 vision transformer and projector and drive 3D interleaved
  MRoPE (`mrope_section=[12, 10, 10]`) for single- and multi-image prompts with
  content-addressed image prefix-cache isolation. Video inputs (`video` /
  `video_url`) are currently out of serving scope and fail fast.
- **Native 5-layer DFly speculative decoding**: `convert_checkpoint.py --load-dfly`
  converts the 5 native Block-FP8/BF16 DFly layers (defaulting
  `dfly_intermediate_size` to `3 * hidden_size = 9216` when omitted by
  `config.json`). Serving runs `W=6` pre-captured verify CUDA graphs with atomic
  rollback across MLA KV, SWA state, and compressed DSA group pages. DFly
  requires `--kv-dtype bfloat16` and fails fast with `fp8_ds_mla`.
- **Precision and KV cache**: `weights.py` handles `bfloat16` and block-FP8
  checkpoints (`float8_e4m3fn` with one BF16 inverse scale per 128 × 128 block
  and dynamic activation quantization). The MLA cache accepts `bfloat16`/`bf16`
  (default) and explicit opt-in `fp8_ds_mla` (for higher concurrency on Hopper
  and SM120). In `host_prefix.py`, the primary host KV page IDs also identify
  the corresponding Flash side state.

## Single-node layouts & GPU architecture support

`plan_layout` in `hy_v4_flash_initializer.py` supports single-node deployments
with world size 1, 2, 4, or 8 on **Hopper (`sm90` / `sm90a`)** and **RTX PRO
(`sm120`)**. Blackwell datacenter (`sm100` / `sm103`) is currently postponed
and fails fast at startup preflight / layout planning.

`HyV4FlashParallelStrategyManager.SUPPORTED_LAYOUTS` declares resident
attention for both phases. A group size of one selects data parallelism
(DP). Larger tensor-parallel (TP) groups must divide the world size.

- By default (`--prefill-moe-mode streamed`), prefill uses DP attention and
  streams experts independently on each rank with `VmmArena` phase memory
  handoff. Decode uses resident expert parallelism (EP) across all ranks.
- With `--prefill-moe-mode resident_ep`, both phases use resident EP across all
  ranks and must have equal attention group sizes. Either phase can supply the
  group size; if both omit it, attention defaults to DP (`tp=1`).
- Whole-model decode CUDA graphs are controlled through the shared opt-in
  `--enable-cuda-graph` / `--cuda-graph-max-bucket-size` /
  `--cuda-graph-num-buckets` policy and are captured prior to readiness with
  zero post-readiness graph builds.

## Dependencies and change scope

Keep Flash checkpoint conversion, publication, tokenizer assets, vision encoder,
DFly draft wiring, layer implementations, layout validation, and decode/verify
graph bindings here. The package imports `batchgen.models.hy.hy_v4` for the
tokenizer base class, weight and publication helpers, attention and routing
routines, and worker diagnostics. Changes to those interfaces affect both
variants.

Shared configuration, phase declarations, worker scheduling and graph
management belong in the corresponding BatchGen core packages. Keep reusable
model wrappers in `batchgen.models.wrappers` and operator dispatch in
`batchgen.ops`. Device kernels belong in the standalone `batchgen_kernels`
package. Keep imports one-way from BatchGen into that package.
