# Deploy Kimi-K3.1-Pro (`moonshotai/Kimi-K3.1-Pro`) on 1×8 B300

`moonshotai/Kimi-K3.1-Pro` (`kimi_k31`) is a 2.9T-parameter hybrid sparse Mixture-of-Experts model with 93 layers (69 KDA linear-attention layers + 24 MLA/DSA sparse-attention layers with a top-2048 FP8 indexer), 92 MoE layers × 896 routed MXFP4 experts (top-16) plus 2 shared BF16 experts, and Block Attention Residuals.

On a single `1×8 NVIDIA B300` node (Blackwell `sm103a`, `268 GiB` HBM3e per GPU, NVLink5), BatchGen serves `Kimi-K3.1-Pro` with **DP=8 prefill** (two-layer expert streaming buffers + NVLS reduce-scatter + DeepGEMM/FlashMLA sparse prefill), **page-level prefix caching** (`--enable-prefix-cache` with dual-region FP8 MLA latent + FP8 DSA indexer keys and batched KDA state snapshots), **TP=8 + DCP=8 + resident EP=8 MXFP4 decode** (`bg_sm100` CUDA decode MoE + `_C_dcp_nvlink` combine + fused AttnRes RMSNorm & NVLink all-reduce), overlapped CPU Gloo `StepScheduler`, and pre-readiness whole-model decode CUDA graphs (`0` post-readiness compiles or captures).

For Hopper `4×8 H20` (`sm90a`) multi-node serving, see [docs/deploy-kimi-k3.1-h20.md](deploy-kimi-k3.1-h20.md).

## 1. Prerequisites

- **Hardware**: 1 node × 8× NVIDIA B300 SXM6 AC (`268 GiB` HBM3e per GPU, NVLink5, Blackwell `sm103a`), and host RAM sized for the replicated native MXFP4 parameter store (`~1.45 TiB`) plus Host KV cache (`--host-kv-cache-size 512`, or larger if RAM permits).
- **Host `/dev/shm` & THP**: Size `/dev/shm` with sufficient room for the `~1.45 TiB` memfd weight store plus `512 GiB` Host KV (`MemTotal` minus `~300 GiB`, mounted with `huge=within_size` where supported) so workers share weights and Host KV cleanly across `/v1/workers/restart`.
- **Build**: Blackwell `sm103a` installation of BatchGen (`batchgen` + `batchgen_kernels`, `./scripts/install_deps.sh --all` on CUDA 13.0) with PyTorch, DeepGEMM, FlashMLA, FlashInfer, `libucx`, and the AOT `sm103a` extensions (`_C_mxfp4_decode_sm100`, `_C_prefill_nvls_rs`, `_C_dcp_nvlink`, `_C_attn_res_rmsnorm`, `_C_attn_res_allreduce_nvlink`, `_C_strided_gated_rmsnorm`, `_C_kda_qkv_conv1d`, `_C_situ_and_mul`, `_C_dsa_fast_topk`, `_C_fused_indexer_k_norm_rope_write_fp8`). Runtime preflight verifies every required extension before startup.
- **Model identifier**: Pass `--model moonshotai/Kimi-K3.1-Pro` and point `--cache-dir` at the downloaded Hugging Face directory (required for `config.json` with `dsa_config` and `encoding_k3.py` tokenization).

## 2. Convert the Checkpoint to Native MXFP4 Layout

Download `moonshotai/Kimi-K3.1-Pro` and convert it once to BatchGen's native MXFP4 expert layout (preserving the 24 DSA indexer tensor groups unquantized):

```bash
huggingface-cli download moonshotai/Kimi-K3.1-Pro \
    --local-dir /shared/models/Kimi-K3.1-Pro

python -m batchgen.tools.convert_checkpoint \
    --model moonshotai/Kimi-K3.1-Pro \
    --input-dir /shared/models/Kimi-K3.1-Pro \
    --output-dir /shared/converted/kimi-k3.1-pro-native \
    --expert-weight-layout native
```

The converter writes an expert-layout sidecar (`expert_weight_layout: native`) verified by the parameter server at startup.

## 3. Architecture & Serving Highlights on Blackwell (1×8 B300)

- **Native MXFP4 resident EP=8 decode (`--expert-weight-layout native --k3-moe-decode-impl bg_sm100`)**: Each GPU holds `112` resident routed experts (`896 / 8`) in native SM100/SM103a MXFP4 layout, paired with `_C_dcp_nvlink` decode context-parallel combine, fused AttnRes RMSNorm & NVLink all-reduce, and FlashInfer fused KDA decode inside pre-captured CUDA graphs.
- **DP=8 long-context prefill**: Uses two-layer routed-expert streaming buffers, `--planned-row-context 3840`, `--prefill-wave-micro-batches 4`, NVLS reduce-scatter (`_C_prefill_nvls_rs`), and sparse DSA prefill (`deep_gemm.fp8_mqa_logits` + `_C_dsa_fast_topk`) for prompts exceeding `index_topk = 2,048`.
- **Dual-region FP8 KV cache + KDA state snapshots + prefix caching (`--kv-dtype fp8_e4m3 --enable-prefix-cache`)**: Stores packed FP8 E4M3 primary MLA latent pages, FP8 page-split DSA indexer keys (`132` bytes/token/layer), and batched-DMA KDA recurrent snapshots in Host KV (`512 GiB` default in the command below), enabling both in-wave and cross-wave prefix reuse up to 64K+ tokens.
- **Do not pass `--enable-deepep`**: Kimi-K3.1-Pro decode uses native NCCL/NVLink expert-parallel exchange.

## 4. Start the Server (1×8 B300)

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1

python -m batchgen.launch_http_server \
    --model moonshotai/Kimi-K3.1-Pro \
    --cache-dir /shared/models/Kimi-K3.1-Pro \
    --converted-ckpt-dir /shared/converted/kimi-k3.1-pro-native \
    --listen-ip 127.0.0.1 \
    --listen-port 10900 \
    --world-size 8 --nnodes 1 --node-rank 0 \
    --kv-dtype fp8_e4m3 \
    --expert-weight-layout native \
    --k3-moe-decode-impl bg_sm100 \
    --planned-row-context 3840 \
    --prefill-wave-micro-batches 4 \
    --max-model-len 73728 \
    --host-kv-cache-size 512 \
    --gpu-memory-frac 0.955 \
    --enable-prefix-cache \
    --parse-thinking \
    --storage-path /shared/storage/kimi-k3.1-pro
```

Verify server readiness:

```bash
curl -s http://127.0.0.1:10900/health
curl -s http://127.0.0.1:10900/v1/models
```

## 5. Submit Batch Jobs

Set `"model": "moonshotai/Kimi-K3.1-Pro"` in Batch API JSONL inputs (supporting `enable_thinking` via `encoding_k3.py`) and follow the [Batch API Guide](batch-api-guide.md). To reproduce the standardized 4-suite BCT benchmarks, see [`benchmarks/README.md`](../benchmarks/README.md).
