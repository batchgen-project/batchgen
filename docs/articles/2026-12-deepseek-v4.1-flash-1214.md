# DeepSeek-V4.1-Flash-1214 (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) on 1×8 H200

> **Published:** 2026-12 (BatchGen `v1.1.4` release candidate — 1×8 H200 Hopper serving + RTX PRO 5000 SM120 support)
> **Model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`deepseek_v41`, 40 layers, 384 routed MXFP4 experts top-6 + 1 shared expert, MXFP8 dense projections, CSA2 FP8 KV cache, 4-channel Hyper-Connections, 2 Engram layers, 32-layer ViT, 3 native DSpark draft layers)
> **Hardware:** `1×8 H200` (8 GPUs, 141 GiB HBM each, NVLink; Hopper `sm90a`) and `1×8 RTX PRO 5000` (Blackwell workstation `sm120`)
> **Key capabilities:** Direct native HF MXFP8/MXFP4 loading without checkpoint conversion, DP=8 batched varlen prefill with Hopper DeepGEMM grouped FP8 MoE (`recipe=(1, 128, 128)`) and DeepGEMM `fp8_mqa_logits` sparse indexer, tiled FlashMLA V4 prefill attention, page-level prefix caching (`--enable-prefix-cache`) with per-page CSA2 side-state and O(1) circular-cursor node allocation, resident EP=8 decode (TP=1 or TP=8 attention), whole-model decode CUDA graphs (`0` post-readiness compiles/captures), 32-layer ViT multimodal inputs, and native DSpark speculative decoding

## 1. Overview & Architecture Highlights

`deepseek-ai/DeepSeek-V4.1-Flash-1214` (`deepseek_v41`) combines 40 sparse MoE layers (384 routed MXFP4 experts with top-6 routing plus 1 shared expert per layer), MXFP8 dense linear projections with `32×32` UE8M0 block scales, Compressed Sparse Attention v2 (CSA2) with FP8 KV cache and a 68-byte packed sparse indexer, 4-channel Hyper-Connections, 2 Engram n-gram embedding layers (`layers.1`, `layers.14`), a 32-layer Vision Transformer (`vision.py`) with a 3×3 aligner, and 3 native DSpark multi-token prediction draft layers (`128` routed experts, top-3, `dspark_block_size=5`).

On a single 8× H200 node, BatchGen serves `DeepSeek-V4.1-Flash-1214` with:

- **Zero-conversion direct Hugging Face loading**: `DeepSeekV41FlashParameterServer` reads native MXFP8/MXFP4 safetensors directly into shared pinned host memory (`~478 GiB`), publishing weights to all 8 workers without running `convert_checkpoint`.
- **Hopper DeepGEMM prefill MoE, DeepGEMM sparse indexer, and tiled FlashMLA V4**:
  - **Prefill MoE**: Converts MXFP4 routed experts per layer to `128×128` blockwise FP8 (`dsv41_mxfp4_to_fp8_128x128`) and executes Hopper DeepGEMM contiguous grouped FP8 GEMMs (`recipe=(1, 128, 128)`), reusing the layer buffer across 16K token sub-chunks and releasing it immediately after each layer.
  - **Prefill sparse indexer & workspace bounding**: Replaces Triton indexer scoring on Hopper with DeepGEMM `fp8_mqa_logits` over aligned 68-byte packed keys, unspecializes `WIDTH` in `dsv41_live_topk_kernel` (`do_not_specialize=["WIDTH"]`) to eliminate context-length JIT recompiles, and tiles FlashMLA V4 prefill with in-place rotary / early buffer release (`~27 GiB` workspace reduction, zero OOM at 64K context).
- **Page-level prefix caching (`--enable-prefix-cache`) & O(1) coordinator allocation**:
  - Stores CSA2 compressed KV side-state per page with refcounted shared-page isolation for both in-wave and cross-wave Host-KV reload up to 64K+ context lengths.
  - Replaces the `O(N)` linear scan in `HostPrefixCacheCoordinator::AllocateNodeLocked()` with a shared circular `next_node_cursor` (ABI v5), eliminating post-prefill CPU stalls on distinct 64K-context waves (`-111.5 s` wave time on `NarrativeQA-64K Distinct`).
- **Resident EP=8 decode & pre-readiness CUDA graphs**:
  - Whole-model decode CUDA graphs (`1..128`) and DeepGEMM/packed kernels are prewarmed before server readiness, yielding `0` `[POST_READINESS]` events across all 8 ranks.

## 2. Performance Results (1×8 H200)

### 2.1 Evaluation Methodology

- **Hardware**: Single node × 8× NVIDIA H200 (141 GiB HBM each, NVLink).
- **Exact-length BCT replay protocol**: Identical `*_replay.jsonl` request sets (`ignore_eos=true`, per-request `max_completion_tokens` recorded from SGLang `1.0.0`, shuffled arrival order `seed=20261013`) replayed end-to-end on both engines with `0` failed requests and **0-diff prompt and completion token counts** across all four suites.
- **1:1 Host-KV memory-tier parity**:
  - **BatchGen** (`be3c515eb`, `--enable-prefix-cache`, `--host-kv-cache-size 450` -> `473.06 GiB` total Host KV, `--gpu-memory-frac 0.85`, `--max-model-len 73728`, `debug-state == {}`, `DP=8` prefill / `DP=8 × EP=8` resident decode).
  - **SGLang `1.0.0`** (`TP=8 × EP=8` with HiCache Host-KV offloading enabled at `479.92 GiB`, matching/slightly exceeding BatchGen's Host-KV budget on the identical node).
- **Single-batch decode C4 protocol**: Matched `prompt ≈ 1,541` tokens, `max_tokens = 256`, `ignore_eos = true`, comparing BatchGen `--decode-attention-tp 8` against SGLang `1.0.0` HiCache across batch sizes `1, 8, 16, 32, 64, 128`.

### 2.2 Standardized 4-Suite Exact-Length BCT Replays (1×8 H200)

| Benchmark | Workload (identical exact-length replay) | SGLang `1.0.0` HiCache BCT | BatchGen BCT | Speedup |
| --- | --- | ---: | ---: | ---: |
| LiveCodeBench (`n=1,024`) | 1,024 coding/reasoning prompts (`542,575` prompt / `2,587,295` completion tokens) | 453.27 s | **240.55 s** | **1.88× faster** |
| MMLU-Pro + LongBench (`n=2,048`) | 2,048 mixed eval prompts (`2,798,514` prompt / `2,528,414` completion tokens) | 618.95 s | **480.55 s** | **1.29× faster** |
| NarrativeQA-64K Grouped (`n=512`) | 64 books × 8 Qs, 64K shared prefix (`32,813,974` prompt / `1,031,028` completion tokens; `87.5%` theoretical shared-prefix ratio `7/8`) | 331.74 s | **321.77 s** | **1.03× faster** |
| NarrativeQA-64K Distinct (`n=312`) | 312 distinct 64K books × 1 Q (`19,996,000` prompt / `373,948` completion tokens, 0% sharing) | 530.66 s | **501.58 s** | **1.06× faster** |

All 4 suites completed with `0` failed requests, `0` empty outputs, `0` OOM warnings, and `0` `[POST_READINESS]` events across all 8 ranks. `NarrativeQA-64K Grouped` and `NarrativeQA-64K Distinct` ran in separate clean server lifecycles (`LC1` and `LC2`) to prevent cross-suite prefix caching across their overlapping books.

### 2.3 Single-Batch Decode Step Latency (1×8 H200, TP=8 + EP=8)

| Concurrency (`BSZ`) | BatchGen (`be3c515eb`, `ms/step`) | SGLang `1.0.0` (`ms/step`) | Relative performance |
| ---: | ---: | ---: | ---: |
| 1 | **6.9** (`gpu_fwd=6.9`) | 7.08 | **1.03× faster** |
| 8 | 9.2 (`gpu_fwd=9.1`) | 8.96 | within 1.03× (`1.027×`) |
| 16 | **10.7** (`gpu_fwd=10.4`) | 11.50 | **1.07× faster** |
| 32 | **12.1** (`gpu_fwd=11.8`) | 14.65 | **1.21× faster** |
| 64 | **15.1** (`gpu_fwd=14.8`) | 22.40 | **1.48× faster** |
| 128 | **18.9** (`gpu_fwd=18.4`, `6,776 tok/s`) | 34.95 | **1.85× faster** |

*(Also validated on 8× RTX PRO 5000 `sm_120` in Wave-1 single-batch decode bring-up: BatchGen beats SGLang `1.0.0` at every concurrency point from `1.03×` at `BSZ=1` to `1.57×` at `BSZ=128`. Standardized 4-suite BCT replays in `v1.1.4` cover 1×8 H200 `sm_90a` only.)*

### 2.4 Accuracy, Prefix-Cache Parity & Operational Verification

- **MMLU-Pro (`n=128`, `--enable-prefix-cache` ON, `temperature=0.0`, `debug-state == {}`)**: BatchGen **`113/128` (`88.28%`)**, `0` extraction failures, `90.4 s` — `+6.25 pp` vs SGLang `1.0.0` (`105/128 = 82.03%`) and `+1.56 pp` vs prefix-OFF baseline (`111/128 = 86.72%`).
- **64K Prefix-Cache ON vs OFF Greedy Parity (in-wave + cross-wave Host-KV reload)**: **`6/6` bit-for-bit identical** prompt token counts and full generated outputs across all 6 64K-context rows (`712`, `210`, `1,355`, `98`, `3,192`, and `4,096` generated tokens; `0` diffs).
- **24-Prompt Shared-Prefix Parity (8.6K prefix)**: `24/24` identical prompt token counts, `12/24` byte-for-byte identical completions, and semantically equivalent answers on the remaining rows under FP8/BF16 GEMM batch-shape rounding.
- **Multimodal ViT & Native DSpark Speculative Decoding**: 32-layer ViT multimodal smoke (`3/3`, `0` post-readiness events) and native DSpark (`--speculative-algorithm dspark --speculative-num-tokens 5`) text smoke (`2/2`) + paired MMLU-Pro `n=128` (**`115/128 = 89.84%`**, `+1.56 pp` vs vanilla `88.28%`, `0` post-readiness events) passed on 1×8 H200 (`sm_90a`, re-verified on `v1.1.4` `main`) and on 1×8 RTX PRO 5000 (`sm_120`, verified during Wave-1 bring-up).
- **Live `/v1/workers/restart`**: Verified `generation 1 -> 2` in `197.65 s` (`failed_batches=0`) while retaining the `~478 GiB` memfd parameter store.
- **Zero post-readiness compilation**: `0` `[POST_READINESS]` non-armed events across all 8 ranks across every lifecycle (`LC1`, `LC2`, prefix-OFF parity, and TP=8 decode C4).

## 3. Deployment Guideline

- **1×8 H200 (Hopper `sm90a`)**: See the complete launch commands, prerequisites, and flag reference in [docs/deploy-deepseek-v4.1-flash-h200.md](../deploy-deepseek-v4.1-flash-h200.md). To reproduce the standardized 4-suite BCT workloads, follow [`benchmarks/README.md`](../../benchmarks/README.md) with `benchmarks/decode_workload.py` and `benchmarks/decode_batch_driver.py`.
- **1×8 Blackwell SM120 (`RTX PRO 5000`, `sm120`)**: See the standalone SM120 deployment guide in [docs/deploy-deepseek-v4.1-flash-sm120.md](../deploy-deepseek-v4.1-flash-sm120.md) for `--gpu-arch blackwell` native FP4/MXFP8 serving, 32-layer ViT multimodal inputs, and native DSpark speculative decoding.

## 4. Related Documentation

- Support Matrix: [docs/support-matrix.md](../support-matrix.md)
- DeepSeek-V4.1-Flash-1214 H200 Deployment Guide: [docs/deploy-deepseek-v4.1-flash-h200.md](../deploy-deepseek-v4.1-flash-h200.md)
- DeepSeek-V4.1-Flash-1214 SM120 Deployment Guide: [docs/deploy-deepseek-v4.1-flash-sm120.md](../deploy-deepseek-v4.1-flash-sm120.md)
- Benchmarks Guide: [benchmarks/README.md](../../benchmarks/README.md)
- Server Flags Reference: [docs/server-flags.md](../server-flags.md)
