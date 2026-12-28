# BatchGen

<p align="center">
  <img src="assets/BatchGen_Icon.png" width="55%" alt="BatchGen">
</p>

<div align="center">

[![GitHub Stars](https://img.shields.io/github/stars/batchgen-project/batchgen?style=social)](https://github.com/batchgen-project/batchgen/stargazers)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

**High-throughput batch inference for large MoE models**

[Selected results](#selected-results) · [Support matrix](docs/support-matrix.md) · [Deployment guides](docs/) · [Batch API](docs/batch-api-guide.md) · [Contributing](CONTRIBUTING.md) · [Paper](https://www.usenix.org/conference/osdi26/presentation/xu-tairan)

</div>

---

## News

<!-- news-rewrite-ack 2026/11: owner-directed consolidation of the two 2026/09 GLM entries into one, and of the v1.1.0 + v1.1.1 entries into one v1.1.1 entry -->
<!-- news-rewrite-ack 2026/11: owner-directed withdrawal of the v1.2.0 release before adoption; the Kimi-K3.1-Pro entry no longer names an unpublished version and ships as v1.1.2 -->
<!-- news-rewrite-ack 2026/12: update the 2026/12 HY4-A49B News entry to index the standardized release article (docs/articles/2026-12-hy4-a49b.md) and add the NarrativeQA-64K (Grouped) prefix-caching benchmark result -->
<!-- news-rewrite-ack 2026/12: retract premature HY4-A49B headline numbers and "Full serving support" wording pending formal baseline tuning sweep, accuracy gate, and release closeout -->
<!-- news-rewrite-ack 2026/12: publish verified 4x8 H20 BF16 text HY4-A49B results on release commit 5ea8a212 with distributed host-weight storage (1,024 GiB/node Host KV) against the completed tuned vLLM 0.35 sweep -->
<!-- news-rewrite-ack 2026/12: refresh HY4-A49B 4-suite BCT, MMLU-Pro, and Clause C4 results to main + PR #957 (a31743634) after merging Wave 4-5b decode optimizations -->
<!-- news-rewrite-ack 2026/12: tighten README News entries to 2-3 lines max with doc links per revised News template -->
<!-- news-rewrite-ack 2026/12: add tencent/Hy4-FP8 block-FP8 Hopper support to the 2026/12 HY4-A49B News entry -->
<!-- news-rewrite-ack 2026/12: add SM120 deployment guide link to the 2026/12 DeepSeek-V4.1-Flash-1214 News entry -->
- **2026/12 — [Kimi-K3.1-Pro (`moonshotai/Kimi-K3.1-Pro`)](docs/articles/2026-12-kimi-k3.1-pro-b300.md) on 1×8 B300 (`v1.1.5`).**
  Adds Blackwell `sm103a` serving with native MXFP4 resident EP=8 decode, DP=8 prefill, DCP=8 NVLink combine, and prefix caching.
  See the [release article](docs/articles/2026-12-kimi-k3.1-pro-b300.md), [B300](docs/deploy-kimi-k3.1-b300.md) / [H20](docs/deploy-kimi-k3.1-h20.md) guides, and [`benchmarks/`](benchmarks/).
- **2026/12 — [DeepSeek-V4.1-Flash-1214 (`deepseek-ai/DeepSeek-V4.1-Flash-1214`)](docs/articles/2026-12-deepseek-v4.1-flash-1214.md) on 1×8 H200 & SM120.**
  Adds Hopper varlen prefill, prefix caching, DeepGEMM MoE/indexer, SM120 native FP4/MXFP8 decode, ViT, and DSpark.
  See the [release article](docs/articles/2026-12-deepseek-v4.1-flash-1214.md), [H200](docs/deploy-deepseek-v4.1-flash-h200.md) / [SM120](docs/deploy-deepseek-v4.1-flash-sm120.md) guides, and [`benchmarks/`](benchmarks/).
- **2026/12 — [HY4-Flash (`tencent/Hy4-flash` & `tencent/Hy4-flash-FP8`)](docs/articles/2026-12-hy4-flash.md) on 1×8 H20.**
  Adds single-node Hopper BF16 and block-FP8 serving with unified DP=8/EP=8 execution, prefix caching, and decode CUDA graphs.
  See the [release article](docs/articles/2026-12-hy4-flash.md), [deployment guide](docs/deploy-hy4-flash-h20.md), and [`benchmarks/`](benchmarks/).
- **2026/12 — [HY4-A49B (`tencent/Hy4` & `tencent/Hy4-FP8`)](docs/articles/2026-12-hy4-a49b.md) on 4×8 H20.**
  Adds Hopper BF16 and block-FP8 text serving with distributed host-weight storage, prefix caching, and decode CUDA graphs.
  See the [release article](docs/articles/2026-12-hy4-a49b.md), [deployment guide](docs/deploy-hy4-h20.md), and [`benchmarks/`](benchmarks/).
- **2026/11 — Kimi-K3.1-Pro support (v1.1.2).**
  Adds 4×8 H20 serving for [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) with a gated sparse-attention indexer, dual-region KV cache, and prefix caching.
  See the [deployment guide](docs/deploy-kimi-k3.1-h20.md).
- **2026/11 — BatchGen v1.1.1.**
  Introduces compact distributed weight storage for Kimi-K3, AOT-prewarmed GLM-5 serving, page-level prefix reuse, restartable workers, and prebuilt Hopper wheels.
  See the [support matrix](docs/support-matrix.md) and [`benchmarks/`](benchmarks/).
- **2026/09 — GLM-5.2-FP8 and GLM-5.3-FP8 on 8×H200.**
  Adds single-node FP8 serving, long-context prefill, and dedicated GLM-5.3 chat and reasoning support.
  See the [GLM-5.2](docs/deploy-glm-5.2-h200.md) and [GLM-5.3](docs/deploy-glm-5.3-h200.md) deployment guides.
- **2026/09 — Kimi-K3** (2.8T-parameter, 896-expert MXFP4, top-16) support —
  multi-node deployment on [2×8 H200](docs/deploy-kimi-k3-h200.md) or
  [4×8 H20](docs/deploy-kimi-k3-h20.md).
- **2026/01 — BatchGen v1.0** released with support for DeepSeek-R1/V3-671B.

## What is BatchGen?

BatchGen is a batch-inference engine for large language models, with a focus on sparse mixture-of-experts (MoE) models and long-context workloads. It minimizes **batch completion time (BCT)**—the time to finish a batch of requests—by coordinating sequence-level scheduling, expert-level batching, and host/device KV-cache movement across GPU clusters.

BatchGen is intended for both production users and researchers: the same batch API can drive offline generation, evaluation, synthetic-data pipelines, test-time scaling, and RL rollouts while exposing the scheduling and systems ideas needed for experimentation.

### Why BatchGen

- **Batch-first execution.** Optimize the completion time of a whole workload, not only single-request latency.
- **Long-context prefill.** Keep large prompt batches productive when model weights and KV state exceed a single GPU's capacity.
- **MoE-aware scheduling.** Reorganize sequence work to form larger expert-level batches and reduce long-tail stragglers.
- **Host KV cache.** Use CPU memory as an extension of the KV-cache hierarchy for workloads that cannot fit entirely on device.
- **Research-friendly controls.** The batch API and deployment scripts make it straightforward to reproduce experiments and compare scheduling policies.

## Selected results

The numbers below are workload-specific measurements, not a universal ranking. Comparisons use the same request set and report the measured wall-clock or throughput metric for that workload. “Faster” is computed as baseline divided by BatchGen.

### End-to-end batch completion (2026/11 – 2026/12)

Batch completion time on identical request sets (same prompts, sampling, and
arrival order), with every baseline tuned on the same hardware and workload via
a recorded sweep; the baseline's best completed configuration is reported (or
completed-row rate where the baseline hits timeout on 64K-context runs).
Full settings and reproduction scripts: [`benchmarks/`](benchmarks/).

| Model and hardware | Workload | BatchGen | Best tuned reference | Faster engine |
| --- | --- | ---: | ---: | ---: |
| [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) (2.9T, MXFP4), 1×8 B300 | LiveCodeBench (`n=1,024`) · Mixed eval (`n=2,048`) · Grouped 64K QA (`n=512`) · Distinct 64K QA (`n=312`) | 486.1 s · 536.0 s · 476.4 s (`87.40%` saved) · 696.8 s | SGLang 0.5.23 · TP=8 × DCP=8 + `512 GiB` HiCache Host-KV (1:1 parity vs BatchGen `512 GiB`): 852.1 s · 931.6 s · 933.2 s · 1,007.1 s | **BG 1.75× · 1.74× · 1.96× · 1.45×** *(4/4)* |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MXFP8/MXFP4), 1×8 H200 | LiveCodeBench (`n=1,024`) · Mixed eval (`n=2,048`) · Grouped 64K QA (`n=512`) · Distinct 64K QA (`n=312`) | 240.6 s · 480.6 s · 321.8 s · 501.6 s | SGLang 1.0.0 · TP=8 × EP=8 + `480 GiB` HiCache Host-KV (1:1 parity vs BatchGen `473 GiB`): 453.3 s · 619.0 s · 331.7 s · 530.7 s | **BG 1.88× · 1.29× · 1.03× · 1.06×** *(4/4)* |
| [HY4-A49B](https://huggingface.co/tencent/Hy4) (BF16 text), 4×8 H20 | LiveCodeBench code/reasoning replay: 1,024 prompts, exact-length replay (`525,883` prompt / `3,622,084` completion tokens) | 947.4 s | vLLM 0.35 · DP=4 × TP=8 × EP=32 tuned Arm A2 (`0` preemptions): 1,764.3 s | **BatchGen 1.86×** |
| [HY4-A49B](https://huggingface.co/tencent/Hy4) (BF16 text), 4×8 H20 | Mixed eval replay (MMLU-Pro + LongBench): 2,048 prompts (`2,796,546` prompt / `5,324,779` completion tokens) | 1,696.7 s | vLLM 0.35 · DP=4 × TP=8 × EP=32 tuned Arm A2 (`0` preemptions): 3,203.0 s | **BatchGen 1.89×** |
| [HY4-A49B](https://huggingface.co/tencent/Hy4) (BF16 text), 4×8 H20 | Long-context QA, distinct 64K books: 312 books × 1 Q (`19.99M` prompt / `985.7K` completion tokens) | 5,450.3 s (312/312; `0.0572 rows/s`) | vLLM 0.35 · DP=4 × TP=8 × EP=32 Arm A (Arm A2 not run): 263/312 at 10,800.8 s timeout (`0.0244 rows/s`) | **BatchGen 2.35×** *(rate)* |
| [HY4-A49B](https://huggingface.co/tencent/Hy4) (BF16 text), 4×8 H20 | Document-grouped 64K QA (zero NarrativeQA books pre-cached): 64 books × 8 Qs = 512 prompts | 2,609.0 s (512/512; `0.1962 rows/s`, 87.48% DP-group-0 prompt saved) | vLLM 0.35 · DP=4 × TP=8 × EP=32 Arm A2 + `1,024 GiB/node` native offload (`0` preemptions): 390/512 at 10,801.3 s cap (`0.0361 rows/s`, `46.31%` hit) *(pure HBM: 435/512 @ 14,401.2 s)* | **BatchGen 5.44×** *(rate, 1:1 Host-KV)* |
| [HY4-A49B-FP8](https://huggingface.co/tencent/Hy4-FP8) (block-FP8), 4×8 H20 | LiveCodeBench (`n=1,024`) · Mixed eval (`n=2,048`) · Grouped 64K QA (`n=512`) · Distinct 64K QA (`n=312`) | 718.0 s · 1,234.2 s · 1,699.9 s · 5,231.1 s | vLLM 0.35 · DP=4 × TP=8 × EP=32 (Grouped: `mp` + `1,024 GiB/node` native offload, `54.51%` hit): 1,324.3 s · 2,130.2 s · **6,353.0 s** (`512/512`) · 5,869.5 s | **BG 1.84× · 1.73× · 3.74×** *(1:1 Host-KV)* · **1.12×** |
| [HY4-Flash-FP8](https://huggingface.co/tencent/Hy4-flash-FP8) (block-FP8), 1×8 H20 | LiveCodeBench (`n=1,024`) · Mixed eval (`n=2,048`) · Grouped 64K QA (`n=512`) · Distinct 64K QA (`n=312`) | 255.8 s · 556.2 s · 519.1 s · 1,883.2 s | vLLM 0.35 · DP=8 (Grouped: `TP=8` + `512 GiB` native offload, `84.27%` hit): 351.8 s · 651.3 s · **1,028.7 s** *(DP=8: 2,102.6 s)* · 1,502.9 s | **BG 1.38× · 1.17× · 1.98×** *(1:1 Host-KV)* · ref 1.25× |
| [HY4-Flash](https://huggingface.co/tencent/Hy4-flash) (BF16), 1×8 H20 | LiveCodeBench (`n=1,024`) · Mixed eval (`n=2,048`) · Grouped 64K QA (`n=512`) · Distinct 64K QA (`n=312`) | 330.8 s · 691.5 s · 625.3 s · 2,151.6 s | vLLM 0.35 · DP=8 (Grouped `seed=20261013`: `TP=8` + `512 GiB` native offload, `83.88%` hit): 333.5 s · 664.5 s · **1,711.2 s** *(file-order TP=8: 804.2 s; DP=8: 2,399.1 s)* · 1,776.5 s | **BG 1.01×** · ref 1.04× · **BG 2.74×** *(1:1 Host-KV; 1.29× vs file-order TP8)* · ref 1.21× |
| [GLM-5.3-FP8](https://huggingface.co/zai-org/GLM-5.3) (753B), 8×H200 | Long-context QA, no cross-request sharing: 312 distinct 64K-token documents × 1 question each (~0.1% cross-request prefix overlap), EOS honoured (cap 4,096) | 2,251.9 s | SGLang 0.5.21 · TP8/DP8-attention/EP8, grouped-tuned stack: 2,909.4 s | **BatchGen 1.29×** |
| [GLM-5.3-FP8](https://huggingface.co/zai-org/GLM-5.3) (753B), 8×H200 | Document-grouped QA: 64 docs × 64K-token shared prefix × 8 questions, 512 requests, EOS honoured (cap 4,096) | 1,381.7 s | SGLang 0.5.21 · TP8/DP8-attention/EP8, 4-arm tuned sweep incl. prefix-aware external router: 1,253.7 s | **reference 1.10×** |
| [Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) (2.8T), 4×8 H20 | Code-generation long decode: 512 LiveCodeBench prompts × forced 4,096 completion tokens | 901.6 s | SGLang 0.5.22 · 3-arm sweep (TP32 and DP4-attention mamba-budget arms): 2,523.6 s | **BatchGen 2.80×** |
| [Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) (2.8T), 4×8 H20 | Diverse mixed eval (384 MMLU-Pro + 128 LongBench), 512 requests × forced 1,024 completion tokens | 348.8 s (mean of 2) | SGLang 0.5.22 · DP4-attention + tuned mamba-cache sweep: 658.5 s (mean of 4) | **BatchGen 1.89×** |
| [Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) (2.8T), 4×8 H20 | same workload | 348.8 s (mean of 2) | vLLM 0.32.0 · TP32 Marlin MoE + EP, memory-utilization sweep: 565.0 s (mean of 2) | **BatchGen 1.62×** |

We publish the grouped row even though the tuned reference wins it: at an
85% prefix-reuse ceiling, a fully configured radix-cache router is the right
tool, and the row documents exactly where that crossover sits. BatchGen's
advantage concentrates where reuse cannot help — long distinct contexts and
long forced decodes under heavy oversubscription.

The 2026/12 Kimi-K3.1-Pro B300 row uses the `v1.1.5` Blackwell `sm103a` release build (`--enable-prefix-cache`, `512 GiB` Host KV, `0` post-readiness compiles/captures; see the [Kimi-K3.1-Pro B300 release article](docs/articles/2026-12-kimi-k3.1-pro-b300.md) and [B300 deployment guide](docs/deploy-kimi-k3.1-b300.md)).

The 2026/12 DeepSeek-V4.1-Flash-1214 row uses the Wave-2 Hopper build (`be3c515eb`, `--enable-prefix-cache`, `0` post-readiness compiles/captures; see the [DeepSeek-V4.1-Flash-1214 release article](docs/articles/2026-12-deepseek-v4.1-flash-1214.md) and [H200 deployment guide](docs/deploy-deepseek-v4.1-flash-h200.md)).

The 2026/12 HY4 rows use the `v1.1.3` release-candidate engine builds (`HY4-A49B` BF16: `a31743634`, `main` + PR `#957`; `HY4-A49B-FP8`: `dcbd5edd`, PR `#965` `3f7067c7b` + PR `#967` `9275eb2fd`; `HY4-Flash` FP8/BF16: PR `#965` `3f7067c7b` + PR `#966` `303c5dad1`; see the [HY4-A49B release article](docs/articles/2026-12-hy4-a49b.md), [HY4-Flash release article](docs/articles/2026-12-hy4-flash.md), [HY4-A49B deployment guide](docs/deploy-hy4-h20.md), and [HY4-Flash deployment guide](docs/deploy-hy4-flash-h20.md)). The 2026/11 GLM-5.3 and Kimi-K3
rows use the v1.1.1 engine and their linked deployment guides (v1.1.1 is v1.1.0
plus the scheduler fix
[#588](https://github.com/batchgen-project/batchgen/pull/588) that the
long-context row depends on; v1.1.2 adds Kimi-K3.1-Pro support on the same
engine without touching those measured paths); baselines were tuned with the
sweeps documented in [`benchmarks/README.md`](benchmarks/README.md), which also
carries the exact workload builders and the batch driver used for every row.

### Recent long-context engineering snapshots

| Model and hardware | Workload | BatchGen | Reference | Advantage | Measured |
| --- | --- | ---: | ---: | ---: | --- |
| [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) (2.9T), 4×8 H20 | 512-request diverse batch, mixed contexts, 1,024-token completions | 402.7 s batch wall | SGLang main (0.5.24.dev825) · TP32 tuned throughput arm: 808.8 s | **2.01× faster** | 2026-11-07 · decode ledger |
| Kimi-K3.1-Pro (2.9T), 4×8 H20 | 512-request batch, 4,096-token completions | 924.6 s batch wall | SGLang main (0.5.24.dev825) · TP32 tuned throughput arm: 2,746.6 s | **2.97× faster** | 2026-11-07 · decode ledger |
| [Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) (2.8T), 2×8 H200 | Exact 64K-token prefill | 116.7 s service wall | SGLang 0.5.18 · TP16/EP16: 166.3 s | **1.42× faster** | 2026-09-03 · `ae374617` |
| Kimi-K2.5 (1.04T), 16× H20 | 255K-token prefill, 16 sequences | 748.9 s | SGLang 0.5.9 · DP8/TP16: 1,202.9 s | **1.61× faster** | 2026-07-10 campaign |
| [GLM-5.2-FP8](https://huggingface.co/zai-org/GLM-5.2-FP8) (753B), 8× H200 | 8×1M accumulated-token prefill, pure DP8 | 20,648 prompt tok/s | SGLang 0.5.18 · DP8 attention / TP8 MoE, tuned CPU offload + chunk: 12,106 prompt tok/s | **1.71× faster** | 2026-09-23 · `954b2bc6` |

These snapshots come from the latest gated campaigns available to this repository. The GLM-5.2 row is the exact eight-prompt, one-request-per-rank workload; it covers prefill and the first sampled token rather than sustained 1M-context decode.

Measurement provenance: the Measured column gives the campaign date and the BatchGen commit (Kimi-K3.1-Pro: the 2026-11-07 decode-ledger cohort — both engines on the same 4×8 H20 group with identical 512-request sets, full per-run manifests in the benchmark ledger, and a baseline arm retuned on-hardware after the ported configuration over-allocated; Kimi-K3: the `ae374617` campaign cohort, 2026-09-03; Kimi-K2.5: the 2026-07-10 long-context campaign, whose engine commit was not recorded in the public note; GLM-5.2: source assembly `954b2bc6` against a bracketed SGLang 0.5.18 chunk/offload sweep from 2026-09-23). The GLM source result still requires final installed-wheel replay. Re-run with the exact topology and baseline versions before using these figures for capacity planning.

The reference column reports the recorded configuration rather than claiming a global optimum. Future hardware-specific tuning campaigns should publish their search space and replace these rows only with directly comparable measurements.

## Supported models and hardware

The [support matrix](docs/support-matrix.md) separates a registered model path from a documented deployment and from a workload with repeatable performance evidence. In short, current deployment guides cover HY4-A49B, HY4-Flash, DeepSeek-R1, Kimi-K3, Kimi-K3.1-Pro, GPT-OSS-120B, GLM-5.1, GLM-5.2, and GLM-5.3; recent benchmark evidence also covers Kimi-K2.5. Experimental paths include MiniMax-M2.5, Kimi-Linear, and related MoE variants. H20 and H200 are the primary validated accelerators; exact model/hardware topology matters.

Current H200 deployment guides and benchmark evidence also cover `deepseek-ai/DeepSeek-V4.1-Flash-1214`.

## Quick start

### Installation

If repository access is restricted, authenticate with GitHub first. The supported full installation is:

```bash
git clone https://github.com/batchgen-project/batchgen.git
cd batchgen
./scripts/install_deps.sh --all
```

`--all` installs the complete runtime: the matching PyTorch build plus FlashAttention, FlashMLA, DeepGEMM, the compiled `batchgen_kernels` package, and BatchGen. The current no-argument form is retained as an alias for the same full install. Use `--from-source` when you need to build the dependencies locally; component flags such as `--flash-attn` or `--batchgen` are available for targeted development installs.

For a manual or component-by-component setup, see [INSTALL.md](docs/INSTALL.md).

### Deploy a server

Choose the guide that matches your model and topology:

- [DeepSeek-V4.1-Flash-1214 (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) on H200](docs/deploy-deepseek-v4.1-flash-h200.md)
- [DeepSeek-V4.1-Flash-1214 (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) on Blackwell SM120](docs/deploy-deepseek-v4.1-flash-sm120.md)
- [HY4-A49B (`tencent/Hy4` & `tencent/Hy4-FP8`) on H20](docs/deploy-hy4-h20.md)
- [HY4-Flash (`tencent/Hy4-flash` & `tencent/Hy4-flash-FP8`) on H20](docs/deploy-hy4-flash-h20.md)
- [GLM-5.2-FP8 on H200](docs/deploy-glm-5.2-h200.md)
- [GLM-5.3-FP8 on H200](docs/deploy-glm-5.3-h200.md)
- [DeepSeek-R1 on H20](docs/deploy-deepseek-r1-h20.md)
- [Kimi-K3 on H200](docs/deploy-kimi-k3-h200.md)
- [Kimi-K3 on H20](docs/deploy-kimi-k3-h20.md)
- [Kimi-K3.1-Pro on H20](docs/deploy-kimi-k3.1-h20.md)
- [GPT-OSS-120B on H20](docs/deploy-gpt-oss-h20.md)

### Submit a batch

After the server is healthy, submit requests through the batch API:

```python
from batchgen.batchgen_client import BatchGenHttpClient

client = BatchGenHttpClient("http://localhost:10900")
batch = client.submit_batch(
    input_file_path="input.jsonl",
    output_file_path="output.jsonl",
    max_decoding_length=256,
)
print(batch["status"])
```

See the [batch API guide](docs/batch-api-guide.md) for JSONL input, polling, retries, and result retrieval.

## Documentation

- [Support matrix](docs/support-matrix.md) — models, hardware, maturity, and evidence level
- [DeepSeek-V4.1-Flash-1214 (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) on H200](docs/deploy-deepseek-v4.1-flash-h200.md) — direct HF loading, Hopper DeepGEMM prefill, prefix caching, ViT multimodal, and native DSpark
- [DeepSeek-V4.1-Flash-1214 (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) on Blackwell SM120](docs/deploy-deepseek-v4.1-flash-sm120.md) — native SM120 MXFP8/MXFP4 CuTe-DSL MoE, PCIe IPC TP=8 decode, ViT multimodal, and native DSpark
- [HY4-A49B (`tencent/Hy4` & `tencent/Hy4-FP8`) on H20](docs/deploy-hy4-h20.md)
- [HY4-Flash (`tencent/Hy4-flash` & `tencent/Hy4-flash-FP8`) on H20](docs/deploy-hy4-flash-h20.md)
- [GLM-5.2-FP8 on H200](docs/deploy-glm-5.2-h200.md) — download, conversion, one-node launch, 1M-context qualification, and memory limits
- [GLM-5.3-FP8 on H200](docs/deploy-glm-5.3-h200.md) — local-SSD staging, one-node launch, reasoning controls, and qualification status
- [Installation](docs/INSTALL.md) — dependency and source-install details
- [Runtime dependency contract](docs/runtime-dependencies.md) — AOT install,
  worktree isolation, startup preflight, and failure interpretation
- [Batch API guide](docs/batch-api-guide.md) — request format and lifecycle
- [Server flags](docs/server-flags.md) — runtime configuration
- [Deployment guides](docs/) — model-specific startup and troubleshooting

## Roadmap

- Stabilize partition and migration primitives.
- Develop more adaptive scheduling policies for resource utilization and workload balance.
- Expand documented model and hardware coverage.
- Support OpenAI-compatible tool calling.

## Citation

We ask that any work, product, or publication that uses BatchGen or code derived from it cite the BatchGen repository and/or the BatchGen paper. GitHub's "Cite this repository" button exports the same metadata from [CITATION.cff](CITATION.cff).

```bibtex
@inproceedings{xu2026batchgen,
  author    = {Tairan Xu and Leyang Xue and Zhan Lu and Jinfu Deng and Hongyang Xiao and Yinsicheng Jiang and Congjie He and Matej Sandor and Le Xu and Luo Mai},
  title     = {{BatchGen}: An Architecture for Scalable and Efficient Batch Inference},
  booktitle = {20th USENIX Symposium on Operating Systems Design and Implementation (OSDI 26)},
  year      = {2026},
  address   = {Seattle, WA},
  pages     = {1125--1141},
  publisher = {USENIX Association},
  month     = jul,
  url       = {https://www.usenix.org/conference/osdi26/presentation/xu-tairan}
}
```

Paper: [BatchGen: An Architecture for Scalable and Efficient Batch Inference](https://www.usenix.org/conference/osdi26/presentation/xu-tairan).

## Acknowledgements

BatchGen learns from and draws on the ecosystem work of [SGLang](https://github.com/sgl-project/sglang) and [vLLM](https://github.com/vllm-project/vllm), among other open-source projects. Parts of our FP8 blockwise grouped GEMM and GQA decode kernels are adapted from Tencent's [hpc-ops](https://github.com/Tencent/hpc-ops); third-party components and their licenses are listed in [NOTICE](NOTICE).

## Contributing

We welcome model integrations, kernels, scheduler improvements, evaluation tooling, documentation, and bug fixes. Start with [CONTRIBUTING.md](CONTRIBUTING.md), then check the [PR Merge Policy Contract](PR_MERGE_POLICY.md) before opening a pull request.

## License

BatchGen is released under the [Apache 2.0 license](LICENSE). Redistributions must retain the [NOTICE](NOTICE) file, which includes the attribution and citation request above.
