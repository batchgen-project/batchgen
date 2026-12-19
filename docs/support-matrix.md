# BatchGen support matrix

This page is the README-specific map of current model support. It is deliberately more conservative than a registry listing: a model can have a code path without having a validated multi-node deployment or repeatable performance data.

## Support levels

- **Documented deployment** — a model-specific guide describes the expected checkpoint format, topology, startup, and known constraints.
- **Benchmark evidence** — the repository contains a recent, reproducible measurement for the listed workload and hardware. This does not imply that BatchGen wins on every workload.
- **Experimental** — the path is available for development or evaluation, but coverage, accuracy, or performance evidence is incomplete.

## GPU Architecture (SM) & Capability Matrix

The SM columns describe contracts on `main`. [Runtime preflight](../batchgen/runtime/runtime_preflight.py) selects dependencies by exact `model_type` and compute capability. The [sync test](../tests/contracts/test_support_matrix_sync.py) checks every model and SM against that selection. Update the table in the same PR as any contract change.

- **Supported** means a deployment guide, qualification run, or benchmark covers at least one configuration on that architecture.
- **Experimental** marks a development path with limited validation.
- **Contract-only** means preflight selects an architecture-specific contract. Deployment remains unqualified here.
- **Default** means preflight uses the base contract because there is no dedicated Blackwell datacenter contract. This gives no assurance that kernels or layouts will work.
- **Unsupported (fail-fast)** means preflight rejects the capability.

Modalities, [speculative decoding](../batchgen/speculative/serving.py), and KV precision summarize model paths. They are reviewed separately and may vary by checkpoint and hardware. A dash means no listed provider. See the deployment evidence below for tested combinations.

| Model type | Model family | SM90 / SM90a (Hopper) | SM100 | SM103 | SM120 | Modalities | Speculative | KV precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `hy_v4_vl` | HY4-A49B (`tencent/Hy4`, `tencent/Hy4-FP8`) | Supported | Contract-only | Contract-only | Unsupported (fail-fast) | Text | Eagle3, DFlash, DFly | BF16 MLA + FP8 DSA |
| `hy_v4_flash` | HY4-Flash (`tencent/Hy4-flash`, `tencent/Hy4-flash-FP8`) | Supported | Default | Default | Unsupported (fail-fast) | Text | — | BF16 MLA + FP8 DSA |
| `deepseek_v41` | DeepSeek-V4.1-Flash-1214 | Supported | Contract-only | Unsupported (fail-fast) | Supported | Text, Image | DSpark | FP8 (CSA2) |
| `deepseek_v4` | DeepSeek-V4 (Flash / Pro) | Experimental | Default | Default | Unsupported (fail-fast) | Text | — | BF16 MLA |
| `deepseek_v3` | DeepSeek-R1 / V3 / V3.2 | Supported | Default | Default | Unsupported (fail-fast) | Text | — | BF16 MLA |
| `deepseek_v2` | DeepSeek-V2 | Experimental | Default | Default | Unsupported (fail-fast) | Text | — | BF16 MLA |
| `glm_moe_dsa` | GLM-5 / GLM-5.1 | Supported | Default | Default | Unsupported (fail-fast) | Text | — | BF16 MLA + BF16 DSA |
| `glm_moe_dsa_5_2` | GLM-5.2 | Supported | Default | Default | Unsupported (fail-fast) | Text | — | BF16 MLA + FP8 DSA |
| `glm_moe_dsa_5_3` | GLM-5.3 | Supported | Contract-only | Contract-only | Unsupported (fail-fast) | Text | Eagle3, DFlash, MTP | BF16 MLA + FP8 DSA |
| `kimi_k31` | Kimi-K3.1-Pro | Supported | Contract-only | Contract-only | Unsupported (fail-fast) | Text | Eagle3, DFlash | BF16 MLA + FP8 DSA |
| `kimi_k3` | Kimi-K3 | Supported | Contract-only | Contract-only | Unsupported (fail-fast) | Text | — | BF16 MLA |
| `kimi_k25` | Kimi-K2.5 / K2.6 | Supported | Default | Default | Unsupported (fail-fast) | Text | — | BF16 MLA |
| `kimi_linear` | Kimi-Linear-48B-A3B | Experimental | Contract-only | Contract-only | Unsupported (fail-fast) | Text | — | BF16 MLA |
| `gpt_oss` | GPT-OSS-120B | Supported | Contract-only | Contract-only | Unsupported (fail-fast) | Text | Eagle3, DFlash | BF16 GQA |
| `minimax_m25` | MiniMax-M2.5 | Experimental | Default | Default | Unsupported (fail-fast) | Text | — | BF16 GQA |
| `mixtral` | Mixtral-8x7B / 8x22B | Experimental | Default | Default | Unsupported (fail-fast) | Text | — | BF16 GQA |

For DeepSeek-V4.1-Flash-1214, the capability allowlist includes SM100 and excludes SM103. The v1.1.4 Hopper benchmarks cover H200. SM120 qualification covers single-batch decode, ViT smoke testing, and DSpark on NVIDIA RTX PRO 5000 72GB Blackwell.

### Open PRs and qualification scope

These results apply only to the linked branches and their prerequisites. They do not change the contracts or deployment claims on `main`.

- [#1016](https://github.com/batchgen-project/batchgen/pull/1016) reports DeepSeek-V4.1-Flash on one node with 8× H20 (SM90a).
- [#1018](https://github.com/batchgen-project/batchgen/pull/1018) and [#1023](https://github.com/batchgen-project/batchgen/pull/1023) report image prefill with HY4-A49B ViT and Kimi-K3.1-Pro MoonViT-V2, respectively. Both used 32 Hopper GPUs with the changes from #1003 and #1037.
- [#1021](https://github.com/batchgen-project/batchgen/pull/1021) covers HY4-Flash multi-frame video. Evidence includes CPU and meta-device checks and inline MP4 integration with #1020. GPU inference remains unconfirmed here.
- [#1024](https://github.com/batchgen-project/batchgen/pull/1024) reports GLM-5.3 FP8 on 8× SM120 with EP offload enabled and CUDA graphs disabled. [#1027](https://github.com/batchgen-project/batchgen/pull/1027) reports HY4-A49B on 16× SM120 with resident EP16. Both runs included prerequisite changes.

## Matrix

| Model family | Approx. scale | Precision / path | Hardware or topology | Support level | Evidence and notes |
| --- | ---: | --- | --- | --- | --- |
| DeepSeek-V4.1-Flash-1214 (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) | 40L MoE (384E MXFP4 top-6 + 1 shared, 32L ViT, 3L DSpark) | Direct HF MXFP8/MXFP4 + CSA2 FP8 KV & 68B sparse indexer | 1×8 H200 (Hopper `sm90a`) · 1×8 RTX PRO 5000 (`sm120`, Wave-1 decode) | Documented deployment · Benchmark evidence (H200) | Single-node `1×8 H200` direct native HF loading (`~478 GiB` memfd, zero conversion), DP=8 batched varlen prefill with Hopper DeepGEMM grouped FP8 MoE (`recipe=(1, 128, 128)`) and DeepGEMM `fp8_mqa_logits` sparse indexer, tiled FlashMLA V4, page-level prefix caching (`--enable-prefix-cache`, per-page CSA2 side-state, O(1) circular cursor), resident EP=8 decode (TP=1 or TP=8 attention), whole-model decode CUDA graphs (`0` post-readiness compiles across 8 ranks), 32-layer ViT multimodal inputs, and native DSpark speculative decoding. **1×8 H200 4-suite exact-length BCT replays** vs SGLang `1.0.0` HiCache (`479.92 GiB` vs BatchGen `473.06 GiB` Host-KV tier parity, 0-diff token counts): **`1.88×`** on LiveCodeBench (`240.55 s` vs `453.27 s`), **`1.29×`** on MMLU-Pro + LongBench (`480.55 s` vs `618.95 s`), **`1.03×`** on NarrativeQA-64K Grouped (`321.77 s` vs `331.74 s`, `87.5%` theoretical shared-prefix ratio), **`1.06×`** on NarrativeQA-64K Distinct (`501.58 s` vs `530.66 s`). Single-batch TP=8 decode passes `6/6` (`BSZ=1` `6.9 ms` `1.03×`, `BSZ=8` `9.2 ms` `1.027×`, `BSZ=16` `10.7 ms` `1.07×`, `BSZ=32` `12.1 ms` `1.21×`, `BSZ=64` `15.1 ms` `1.48×`, `BSZ=128` `18.9 ms` `1.85×` / `6,776 tok/s`); MMLU-Pro `n=128` **`88.28%`** (`113/128`); 64K prefix ON vs OFF greedy parity **`6/6` bit-exact** (up to `4,096` gen tokens); live `/v1/workers/restart` verified (`197.65 s`, `0` batch errors). RTX PRO 5000 (`sm120`) single-batch decode, ViT smoke, and DSpark were verified in Wave-1 (H200-only BCT scope in `v1.1.4`). See the [DeepSeek-V4.1-Flash-1214 release article](articles/2026-12-deepseek-v4.1-flash-1214.md), [H200 deployment guide](deploy-deepseek-v4.1-flash-h200.md), and [SM120 deployment guide](deploy-deepseek-v4.1-flash-sm120.md). |
| HY4-A49B (`tencent/Hy4`, `tencent/Hy4-FP8`) | 78L MoE (256E top-8, ~49B active) | BF16 & Block-FP8 (128×128 E4M3) + page-split FP8 DSA indexer | 4×8 H20 guide (Hopper text) | Documented deployment · Benchmark evidence | 4×8 H20 Hopper text scope with multi-node distributed host-weight storage (`~395 GiB/node` BF16 / `~208 GiB/node` FP8, `1,024 GiB/node` = `4.0 TiB` Host KV, zero runtime cross-node weight transfers under `resident_ep`), unified DP=4 × TP=8 × EP=32, DeepGEMM 3-D masked grouped FP8 MoE decode (`B<=1024`) + persistent dual-tile TMA BF16 MoE, single-stream `PyNccl` 1-hop DP4 P2P & symmetric-memory TP8 collectives, whole-model decode CUDA graphs (`0` post-readiness compiles), dual-region KV cache, and cold-start in-wave/cross-wave prefix caching (`--enable-prefix-cache`). **BF16** (`a31743634`) vs workload-optimal vLLM 0.35 (with `1,024 GiB/node` native offload on Grouped for 1:1 Host-KV parity): `1.86×` on LiveCodeBench (`947.4 s`), `1.89×` on MMLU-Pro + LongBench (`1,696.7 s`), `2.35×` (rate) on NarrativeQA-64K Distinct (`5,450.3 s`), `5.44×` (rate, 1:1 Host-KV parity; `6.50×` vs pure-HBM; `87.48%` saved) on Grouped (`2,609.0 s`), C4 `B=384` `63.65 ms/step` 2-run mean (`1.44×`), MMLU-Pro `81.25%`. **Block-FP8** (`tencent/Hy4-FP8`, `dcbd5edd`, `47.69 GiB/rank` GPU KV) vs workload-optimal vLLM 0.35 (with `1,024 GiB/node` native offload on Grouped): `1.84×` on LiveCodeBench (`718.0 s`), `1.73×` on MMLU-Pro + LongBench (`1,234.2 s`), `3.74×` (`1,699.9 s` vs `6,353.0 s` full `512/512`, 1:1 Host-KV parity; `5.78×` vs pure-HBM; `87.48%` saved) on Grouped, `1.12×` on Distinct (`5,231.1 s`), C4 `B=384` `60.8 ms/step` (`0.999×` vLLM; `B=512` `7,464 tok/s`), MMLU-Pro `83.59%` (`107/128`, `1.98×` faster). See the [HY4-A49B release article](articles/2026-12-hy4-a49b.md) and [deployment guide](deploy-hy4-h20.md). |
| HY4-Flash (`tencent/Hy4-flash-FP8`, `tencent/Hy4-flash`) | 42L MoE (512E top-16, ~12B active) | Block-FP8 (128×128 E4M3) & BF16 + compressed FP8 DSA indexer | 1×8 H20 guide (Hopper only) | Documented deployment · Benchmark evidence | Single-node `1×8 H20` unified DP=8 × TP=1 × EP=8 resident execution with DeepGEMM 3-D masked grouped FP8 MoE (`B<=1024`), Hopper persistent dual-tile TMA BF16 MoE (`E_local=64`), tiled 32K prefill (`21 GiB` workspace), refcounted prefix-shared compressed group pages (`--enable-prefix-cache`), sync-free GPU-resident sampling, and whole-model decode CUDA graphs (`0` post-readiness compiles). FP8 vs workload-optimal vLLM `0.35` (`DP8` on non-overflow suites; `TP8` + `512 GiB` native offload on Grouped for 1:1 Host-KV parity): `2.38×` faster pure decode at `B=512` (`15,515 tok/s`, `3.44×` at `B=1024`: `22,456 tok/s`), `1.38×` on LiveCodeBench (`255.79 s`), `1.17×` on MMLU-Pro + LongBench (`556.16 s`), `1.98×` (`519.12 s` vs `1,028.73 s`, 1:1 Host-KV parity; `4.05×` vs pure-HBM `DP8`; `87.48%` saved in 1 wave) on NarrativeQA-64K Grouped, MMLU-Pro `87.50%` (`112/128`). BF16 vs workload-optimal vLLM `0.35`: `1.86×` at `B=512` (`10,281 tok/s`, `2.91×` at `B=1024`: `16,025 tok/s`), `1.01×` on LiveCodeBench (`330.84 s`), `2.74×` (`625.29 s` vs `1,711.16 s` `TP8` + `512 GiB` native offload under `seed=20261013`; `1.29×` vs sequential file-order `TP8` `804.18 s`; `3.84×` vs `DP8` `2,399.07 s`) on NarrativeQA-64K Grouped, MMLU-Pro `86.72%` (`111/128`). vLLM `0.35` leads NarrativeQA-64K Distinct (`ref 1.25×` FP8 / `1.21×` BF16) and BF16 Mixed Eval (`ref 1.04×`). See the [HY4-Flash release article](articles/2026-12-hy4-flash.md) and [deployment guide](deploy-hy4-flash-h20.md). |
| DeepSeek-R1 / V3 | 671B | FP8 | 2×8 H20 guide; H200 evaluation | Documented deployment · Benchmark evidence | Published OSDI'26 BCT results: 1.66× faster than SGLang-Opt on 16×H20 for 8K → 2K. |
| Kimi-K2.5 | 1.04T | INT4 / W4A16 | 16× H20 long-context campaign | Benchmark evidence | 255K prefill comparison uses SGLang 0.5.9 DP8/TP16: 1.61× faster in the recorded workload. |
| Kimi-K3 | 2.8T | MXFP4, 896 experts | 2×8 H200; 4×8 H20 guides | Documented deployment · Benchmark evidence | Exact-64K comparison uses SGLang 0.5.18 TP16/EP16: 1.42× faster in the recorded workload. |
| Kimi-K3.1-Pro | 2.8T | MXFP4, 896 experts + DSA indexer | 4×8 H20 guide | Documented deployment | Gated sparse attention on the 24 full-attention layers; validated end to end with an MMLU-Pro smoke and a 512-request mixed eval batch. Hopper (sm90a) only. |
| GLM-5 / GLM-5.1 | 754B (≈40B active) | FP8 | H20 support note | Documented deployment | Deployment and validation instructions are available; performance coverage is workload-dependent. |
| GLM-5.2 | 753B MoE | FP8 | 1×8 H200 guide and long-context prefill campaign | Documented deployment · Benchmark evidence | The pure-DP8 `8×1M` comparison uses the best completed SGLang 0.5.18 chunk/offload point: 1.71× faster in the recorded workload. Final installed-wheel replay remains required. |
| GLM-5.3 | 753B MoE | FP8 | 1×8 H200 deployment guide and MMLU-Pro qualification | Documented deployment | A 2,048-request MMLU-Pro batch completed without worker errors on the qualified configuration. Shares the GLM-5.2 architecture and long-context prefill path. |
| GPT-OSS-120B | 117B (≈5.1B active) | MXFP4 | H20 deployment guide | Documented deployment · Experimental | Functional path is documented; no comparable recent end-to-end advantage is claimed here. |
| MiniMax-M2.5 | 230B (≈10B active) | FP8 | H20 testbed | Experimental | Registered and tested; broader deployment and performance coverage is still being expanded. |
| Kimi-Linear-48B-A3B | 48B | BF16 | Development testbed | Experimental | Useful for integration testing; not a current headline performance target. |

### Known limitations in v1.1.4

- DeepSeek-V4.1-Flash-1214 (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) full 4-suite BCT benchmark coverage in `v1.1.4` is **single-node `1×8 H200` (Hopper `sm90a`)** only.
- Blackwell workstation (`1×8 RTX PRO 5000`, `sm120`) coverage in `v1.1.4` covers Wave-1 single-batch decode latency, 32-layer ViT multimodal smoke, and DSpark speculative decoding; standardized multi-suite BCT replays on `sm120` are out of scope for `v1.1.4`.
- `--enable-prefix-cache` telemetry on `DeepSeek-V4.1-Flash-1214` currently emits per-request reuse markers rather than aggregate cached-token counts; the `87.5%` figure for `NarrativeQA-64K Grouped` reflects the dataset's `7/8` shared-prefix structure.

### Known limitations in v1.1.3

- HY4 family support (`tencent/Hy4`, `tencent/Hy4-FP8`, `tencent/Hy4-flash`, `tencent/Hy4-flash-FP8`) in `v1.1.3` is **Hopper (`sm90a`) text-only**; Blackwell (`sm100`) and vision-tower (`vit`) paths remain out of scope and fail fast at startup preflight.
- HY4-Flash is single-node (`1×8 H20`) only in `v1.1.3`.
- `--decode-eplb-mode fixed` applies only to BF16 `tencent/Hy4` and is explicitly refused on `tencent/Hy4-FP8`.

### Known limitations in v1.1.2

- Kimi-K3.1-Pro supports the prefix cache (`--enable-prefix-cache`) for reuse inside a planned prefill wave, as Kimi-K3 does; the cached pages carry both KV regions (MLA latent and FP8 index keys).
- Kimi-K3.1-Pro's sparse-attention extensions are Hopper (sm90a) builds; an SM100 build is refused by the runtime preflight.
- Kimi-K3.1-Pro with `--enable-deepep` is unsupported, as for Kimi-K3.

### Known limitations in v1.1.0

- Kimi-K3 with `--enable-deepep` is not supported. Kimi-K3 decode uses the default NCCL expert-parallel exchange; launch it without `--enable-deepep`.
- Multi-node Kimi-K3 uses the distributed host-weight store by default. The replicated parameter server needs an explicit `--replicated-weights` and room for the whole checkpoint in host memory on every node.

### How to read this table

“Benchmark evidence” means that the exact model, precision, topology, and workload are recorded. It is not a promise of a general speedup over vLLM or SGLang. In particular, long-context prefill, decode-heavy batches, host-memory pressure, and request-length distributions can change the relative result substantially.

For a production rollout, start from the deployment guide, confirm the checkpoint and topology, then run a representative batch from your own workload. For a research comparison, record the BatchGen commit, baseline version, GPU topology, input/output lengths, batch size, and whether host KV cache or offloading is enabled.

## Related guides

- [DeepSeek-V4.1-Flash-1214 (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) on H200](deploy-deepseek-v4.1-flash-h200.md)
- [DeepSeek-V4.1-Flash-1214 (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) on Blackwell SM120](deploy-deepseek-v4.1-flash-sm120.md)
- [HY4-A49B (`tencent/Hy4` & `tencent/Hy4-FP8`) on H20](deploy-hy4-h20.md)
- [HY4-Flash (`tencent/Hy4-flash` & `tencent/Hy4-flash-FP8`) on H20](deploy-hy4-flash-h20.md)
- [DeepSeek-R1 on H20](deploy-deepseek-r1-h20.md)
- [Kimi-K3 on H200](deploy-kimi-k3-h200.md)
- [Kimi-K3 on H20](deploy-kimi-k3-h20.md)
- [GPT-OSS-120B on H20](deploy-gpt-oss-h20.md)
- [GLM-5.2-FP8 on H200](deploy-glm-5.2-h200.md)
- [GLM-5.3-FP8 on H200](deploy-glm-5.3-h200.md)
- [GLM-5.1 support notes](support-glm-5.1.md)
