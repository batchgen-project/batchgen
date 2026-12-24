# DeepSeek-V4.1-Flash-1214

This package loads the native Hugging Face checkpoint and binds the text
decoder, vision tower and DSpark draft layers to BatchGen workers.
`DeepSeekV41FlashForCausalLM` is the single-rank CPU reference.
`DeepSeekV41FlashServingModel` runs the GPU path and never dispatches to the
CPU model.

## Checkpoint contract

`DeepSeekV41FlashConfig` checks the released dimensions and layer schedules.
Layer IDs below are zero-based. `checkpoint_shapes()` describes storage on
disk and `build_v41_weight_contract()` describes sharding and conversion.

| Component | Dimensions and behavior |
|-----------|-------------------------|
| Text | 40 layers, vocabulary 129280, `hidden_size=5120`, maximum context 1048576 (YaRN factor 16 from 65536) |
| Multi-head Latent Attention (MLA) | 64 query heads, one shared KV head, `head_dim=512` including 64 rotary channels. Query rank 1280, 8 output groups of rank 1024 each. |
| MoE | `moe_intermediate_size=2304`. Each token selects 6 of 384 routed MXFP4 experts and also uses one shared expert. The router normalizes the selected square-root softplus scores and scales them by 1.5. |
| Shifted Hyper-Connections | 4 residual channels, 20 Sinkhorn iterations. The incoming pre-mix acts on this sublayer. Only the new pre-mix passes to the next sublayer. |
| Engram | `layers.1` and `layers.14` hash 2-, 3- and 4-grams with 8 heads of width 256 per order. The host tables have 384006168 and 384016682 rows respectively. |
| Vision | 32-layer ViT, 14×14 patches, width 1024, 16 heads, MLP width 2816. The 3×3 aligner maps 9216 concatenated features to width 5120. |
| Native DSpark multi-token prediction | Three draft layers (`mtp.0` through `mtp.2`) use target taps 37, 38 and 39, 128 routed experts with top-3 routing, `dspark_block_size=5` and Markov rank 256. |

## MLA and Compressed Sparse Attention v2 (CSA2)

Every layer has a 128-token window and an attention sink. Layers 0–1 use
only the window. Layers 2–19 add one sparse row per pair of tokens and
layers 20–39 add one per token. All three draft layers use ratio 0.

KV sources 2, 8, 14 and 20 publish latents and index keys. Layers 2, 8,
14, 20, 24, 28, 32 and 36 refresh the selection. Intervening layers reuse
it. The sparse indexer uses `index_n_heads=32`, `index_head_dim=128` and
`index_topk=512`. Layer 20 supplies up to 2048 candidate blocks of 8 rows
for subsequent filtering.

A 64-token page ID also identifies the side records. The byte counts below
are per stored row, before any backend-specific conversion.

| Record | Payload | Scales | Bytes |
|--------|---------|--------|------:|
| FP8 window KV | 512 E4M3FN values | 16 UE8M0, one per 32 values | 528 |
| Compressed KV | 512 E2M1 values packed into 256 bytes | 32 E4M3, one per 16 values | 288 |
| Packed sparse index key | 128 E2M1 values packed into 64 bytes | 4 UE8M0, one per 32 values | 68 |

Verification reads committed history and stages private deltas. Commit
publishes accepted lengths and their state, including Engram history and
unfinished compressor pairs. Abort discards the pending changes.

## Precision and serving backends

Attention and activations use BF16. Native MXFP8 dense projections use
E4M3FN weights with one UE8M0 scale per 32×32 block and dynamic activation
scales per 32 values. The loader expands `wo_a` to BF16 and consumes its
scale. Routed MXFP4 matrices pack two E2M1 values per byte with one UE8M0
scale per 32 values in each row. Shared expert projections use MXFP8.

`plan_layout` requires eight ranks on one node. DP8 prefill streams
attention and MoE weights. Decode keeps contiguous EP8 expert shards
resident (48 backbone or 16 draft experts per rank). Decode attention
defaults to replicated weights and accepts TP8 via `--decode-attention-tp=8`.

- **Hopper SM90 (H200 server).** With DeepGEMM available, streamed backbone
  prefill at 256 or more rows converts MXFP4 weights to 128×128-block FP8
  for grouped GEMMs. Smaller batches and missing grouped support use Marlin.
  Prepared Humming can handle reduced outputs at 16 or more rows. Eligible
  index scoring uses DeepGEMM `fp8_mqa_logits` with a Triton variable-length
  fallback. FlashMLA availability gates the optimized attention path.
  Collectives use PyTorch symmetric memory.
- **Blackwell SM120 (workstation).** Routed MoE requires FlashInfer SM12x
  CuTe-DSL MXFP8 × MXFP4 kernels. Dense `mm_mxfp8` consumes swizzled UE8M0
  scales. TP8 tries FlashInfer `PcieIpcAllReduceWorkspace`. A handled import
  or construction failure, an incompatible workspace API, or an unsupported
  reduction shape warns once per communicator and falls back to `PyNccl`.
  If `prepare()` fails for the configured graph shapes, the worker destroys
  the workspace and raises `RuntimeError` before capture.

## Files

| Role | Files and responsibilities |
|------|----------------------------|
| Configuration and loading | `__init__.py` exports the reference API. `config.py` validates the HF schema. `set_basic_config.py` fixes dtypes and checkpoint shapes. `tensor_contract.py` normalizes names, shards and converts weights. |
| | `deepseekv41_flash_initializer.py` sizes weights and KV storage. `deepseekv41_flash_parameter_server.py` publishes shared host tensors. `wrappers.py` stages streamed layers or binds resident shards. |
| Eager CPU reference | `model.py` runs the target and exposes hidden taps. `csa2.py` implements sparse attention and multi-pool state. `engram.py` handles token mapping, hashing and host lookups. |
| Serving attention | `serving_csa2.py` projects queries, selects rows and attends over paged history. `serving_kv.py` manages window and side storage, host pages and format conversion. |
| Serving MoE and residuals | `serving_moe.py` routes tokens and combines shared and routed outputs. `serving_mxfp8.py` dispatches dense projections. `serving_fp4_moe.py` prepares and runs grouped experts. |
| | `serving_ep8.py` manages rank exchange and TP reductions. `serving_hc.py` applies shifted mixes. `serving_engram.py` gathers mapped host rows and gates the residual. |
| Multimodal input | `tokenizer.py` renders chat inputs. `image_processor.py` plans image grids and prepares patches. `vision.py` runs the ViT, aligns features and merges embeddings. |
| Draft, graphs and runtime | `serving_draft.py` binds DSpark weights. `decode_cuda_graph.py` captures and replays decoder and verifier graphs. `worker_runtime.py` manages phase transitions and transactional verification. |
| | `Parallel_Strategy_Manager.py` validates layouts and binds phases. `serving_model.py` assembles the network and exposes the draft and target interfaces. |

## Dependencies and change scope

Keep checkpoint mapping, layer composition, page formats and phase bindings
here. Update the shape contract and its consumers together when storage
changes. The model uses `batchgen.config`, `batchgen.contracts`, the native
loader in `batchgen.runtime`, shared model wrappers, `batchgen.cuda_graph`
and `batchgen.speculative`. Shared MoE operators live in `batchgen.ops.moe`.
Model code imports `batchgen_kernels.triton` and `batchgen_kernels.ue8m0`.
`batchgen_kernels` must never import `batchgen`. Keep scheduling, page
allocation policy and shared kernel implementations in their owning packages.
