# BatchGen support matrix

This page is the README-specific map of current model support. It is deliberately more conservative than a registry listing: a model can have a code path without having a validated multi-node deployment or repeatable performance data.

## Support levels

- **Documented deployment** — a model-specific guide describes the expected checkpoint format, topology, startup, and known constraints.
- **Benchmark evidence** — the repository contains a recent, reproducible measurement for the listed workload and hardware. This does not imply that BatchGen wins on every workload.
- **Experimental** — the path is available for development or evaluation, but coverage, accuracy, or performance evidence is incomplete.

## Matrix

| Model family | Approx. scale | Precision / path | Hardware or topology | Support level | Evidence and notes |
| --- | ---: | --- | --- | --- | --- |
| HY4-A49B (`tencent/Hy4`) | 78L MoE (256E top-8, ~49B active) | BF16 + page-split FP8 DSA indexer | 4×8 H20 guide (BF16 text) | Documented deployment · Benchmark evidence | 4×8 H20 BF16 text scope with multi-node distributed host-weight storage (`~395 GiB/node`, `1,024 GiB/node` = `4.0 TiB` Host KV, `0.0 s` cross-node transfer wait), unified DP=4 × TP=8 × EP=32, single-stream `PyNccl` 1-hop DP4 P2P & symmetric-memory TP8 collectives, whole-model decode CUDA graphs, dual-region KV cache, and cold-start in-wave/cross-wave prefix caching (`--enable-prefix-cache`). On identical replay sets (`a31743634`, `main` + PR `#957`) vs tuned vLLM 0.35: `1.86×` faster on LiveCodeBench (1,024), `1.89×` faster on MMLU-Pro + LongBench (2,048), `2.35×` faster (completed-row rate) on NarrativeQA-64K Distinct (312), and `6.50×` faster (completed-row rate, 87.48% DP-group-0 prompt tokens saved in-wave) on NarrativeQA-64K Grouped (512); matched-concurrency (`B=384`, `ctx=1024`) pure decode `63.4 ms/step` (`1.44×` faster than vLLM `91.42 ms/step`); MMLU-Pro `n=128` `81.25%` (`185.5 s`) vs vLLM `80.47%` (`551.0 s`). See the [HY4-A49B release article](articles/2026-12-hy4-a49b.md) and [deployment guide](deploy-hy4-h20.md). |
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

- [HY4-A49B (`tencent/Hy4`) on H20](deploy-hy4-h20.md)
- [DeepSeek-R1 on H20](deploy-deepseek-r1-h20.md)
- [Kimi-K3 on H200](deploy-kimi-k3-h200.md)
- [Kimi-K3 on H20](deploy-kimi-k3-h20.md)
- [GPT-OSS-120B on H20](deploy-gpt-oss-h20.md)
- [GLM-5.2-FP8 on H200](deploy-glm-5.2-h200.md)
- [GLM-5.3-FP8 on H200](deploy-glm-5.3-h200.md)
- [GLM-5.1 support notes](support-glm-5.1.md)
