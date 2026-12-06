# <Model Name> (`<hf-org/model-id>`) on <Hardware Topology>

> **Published:** YYYY-MM
> **Model:** [`<hf-org/model-id>`](https://huggingface.co/<hf-org/model-id>)
> **Hardware:** `<N>×<G> <GPU>` (e.g. `4×8 H20`)
> **Key capabilities:** <parallelism layout, KV hierarchy, prefix caching, CUDA graphs, quantization>

## 1. Overview & Architecture Highlights

Briefly summarize the model architecture (layers, active/total parameters, attention & MoE design, sparse indexer / recurrent state / hyper-connections if any) and how BatchGen maps it onto the target cluster.

## 2. Performance Results

### 2.1 Evaluation Methodology

State the exact hardware, software versions (BatchGen commit/tag and tuned open-source baseline version/commit + full launch configuration), KV oversubscription ratios, timing boundary (end-to-end Batch Completion Time, BCT, after warmup), and exact-length replay protocol (`benchmarks/decode_workload.py replay`).

### 2.2 Standardized Public Evaluation Benchmarks

| Benchmark | Workload | GPU KV Oversubscription | BatchGen BCT | Baseline BCT | Speedup |
|---|---|---:|---:|---:|---:|
| NarrativeQA-64K (Distinct) | 312 rows, distinct 64K books | `X.XX×` | `... s` | `... s` | **`X.XX× faster`** |
| NarrativeQA-64K (Grouped, Prefix Cache ON) | 512 rows, 64 books × 8 Qs | `X.XX×` | `... s` | `... s` | **`X.XX× faster`** |
| LiveCodeBench | 1,024 rows, long reasoning | `X.XX×` | `... s` | `... s` | **`X.XX× faster`** |
| MMLU-Pro + LongBench | 2,048 rows, mixed eval | `X.XX×` | `... s` | `... s` | **`X.XX× faster`** |

### 2.3 Prefix Caching & Numerical Parity

Summarize prefix-cache hit rate / saved tokens, cache-hit vs uncached parity verification, and repetition / output-quality checks.

## 3. Deployment Guideline

### 3.1 Prerequisites & Checkpoint Conversion

List GPU count, host RAM, `/dev/shm` sizing, software dependencies, and checkpoint preparation commands (if any).

### 3.2 Launch Commands

Provide exact, reproducible multi-node (or single-node) launch commands for both standard serving and `--enable-prefix-cache` serving.

### 3.3 Submitting Batch Jobs & Reproducing Benchmarks

Show how to submit Batch API workloads and reproduce the standardized benchmarks using `benchmarks/decode_workload.py` and `benchmarks/decode_batch_driver.py`.

## 4. Related Documentation

- Support Matrix: [docs/support-matrix.md](../support-matrix.md)
- Model Deployment Reference: [docs/deploy-<model>.md](../deploy-<model>.md)
- Benchmarks Guide: [benchmarks/README.md](../../benchmarks/README.md)
- Server Flags Reference: [docs/server-flags.md](../server-flags.md)
