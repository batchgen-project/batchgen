# Deploy DeepSeek-V4.1-Flash (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) on 8× H200

`deepseek-ai/DeepSeek-V4.1-Flash-1214` (`deepseek_v41`) is a 40-layer sparse Mixture-of-Experts (MoE) model with 384 routed experts (top-6) plus 1 shared expert per layer (`hidden_size=5120`, `moe_intermediate_size=2304`, `num_attention_heads=64`, `head_dim=512`), 4-channel Hyper-Connections, 2 Engram n-gram embedding layers (`layers.1`, `layers.14`), a 32-layer Vision Transformer (`vision.py`) with a 3×3 aligner for image inputs, Compressed Sparse Attention v2 (CSA2) with FP8 KV cache and a 1,048,576-token context window, and 3 native DSpark multi-token prediction (MTP) layers (`128` routed experts, top-3, `dspark_block_size=5`).

On a single **8× NVIDIA H200** node (Hopper `sm90a`), BatchGen loads the native Hugging Face safetensors checkpoint directly (no offline conversion step) and serves it with **streamed DP=8 prefill**, **resident EP=8 decode** (`--decode-attention-tp 1` or `8`), **whole-model decode CUDA graphs**, **image multimodal inputs**, and optional **native DSpark speculative decoding**.

## 1. Prerequisites

- **Hardware**: 1 node × 8× NVIDIA H200 (141 GiB HBM3e each, Hopper `sm90a`) with NVLink.
- **Host RAM**: Size host memory for the shared host-weight envelope plus `--host-kv-cache-size` and OS headroom:
  - **Shared host weights (`665.44 GiB`)**: `475.26 GiB` native checkpoint tensors + `188.83 GiB` pinned Engram embedding tables + `1.34 GiB` BF16 `wo_a` output-projection expansion.
  - **CSA2 FP8 Host KV cache**: each sequence consumes `2.58 MiB` fixed for the 40-layer, 128-token sliding window (`40 × 128 × 528 B`, 512 FP8 elements + 16 UE8M0 scale bytes) plus `24 KiB` for the compressor tail, and grows linearly by **`890 B/token`** (`720 B/tok` compressed KV across sources `[2, 8, 14, 20]` + `170 B/tok` sparse indexer). That corresponds to `58.23 MiB` per 64K-token sequence and `892.60 MiB` per 1M-token sequence.
- **Build**: Hopper (`sm90a`) installation of BatchGen and `batchgen_kernels` (`./scripts/install_deps.sh --all`) with `libucx` and the AOT `batchgen_kernels.moe._C_marlin_grouped_gemm` extension. Installing FlashInfer enables the optional SM90 Humming fused MXFP4 MoE path alongside Marlin MXFP4 v2.
- **Model identifier**: pass `--model deepseek-ai/DeepSeek-V4.1-Flash-1214` (aliases `DeepSeek-V4.1-Flash` and `deepseek_v41` are also accepted).

## 2. Stage the Checkpoint (No Conversion Required)

Download or stage the native Hugging Face checkpoint to fast local storage on the node:

```bash
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --local-dir /local/models/DeepSeek-V4.1-Flash-1214
```

`DeepSeek-V4.1-Flash-1214` declares `requires_converted_ckpt=False` — do **not** run `batchgen.tools.convert_checkpoint`. At startup, `DeepSeekV41FlashParameterServer` validates `model.safetensors.index.json` and every shard's shapes and dtypes (native MXFP8 dense projections with `32×32` UE8M0 scales, packed MXFP4 routed experts with group-32 UE8M0 scales, BF16 embeddings/norms/vision weights, and FP32 HC/router tensors), expands `wo_a` into a temporary staging buffer, and publishes shared pinned host memory directly to all 8 workers.

## 3. Architecture & Serving Highlights on Hopper

- **Phase-specialized single-node parallelism (`world_size=8`, `nnodes=1`)**:
  - **Prefill**: replicated DP=8 attention with streamed MoE weights (`--prefill-moe-mode streamed`, default).
  - **Decode**: resident EP=8 routed experts (`48` backbone experts and `16` DSpark experts per GPU) paired with either **DP=8 decode attention** (`--decode-attention-tp 1`, default) or **TP=8 decode attention** (`--decode-attention-tp 8`).
- **Hopper MXFP4 / MXFP8 kernels & collectives**:
  - Routed MXFP4 experts execute on Hopper via FlashInfer SM90 Humming (`use_wfp4afp8_humming`) when available, or BatchGen's AOT Marlin MXFP4 v2 grouped GEMM (`marlin_grouped_m16_mxfp4_v2`).
  - Dense MXFP8 projections use pre-validated UE8M0 block scales with BF16 activations.
  - Rank-local EP=8 / TP=8 decode collectives use NVLink symmetric memory (`torch.distributed._symmetric_memory`) when available, with logged PyNccl fallback.
- **Whole-model decode CUDA graphs**: required and captured during worker initialization (`--enable-cuda-graphs`).

## 4. Prepare the Host & Start the Server

Verify host cleanliness and transparent hugepage settings on a dedicated 8× H200 node before launch. On multi-socket hosts, launch under `numactl --interleave=all` so the `665.44 GiB` shared weight pool and Host KV cache distribute evenly across NUMA nodes.

### 4.1 Standard Decoding (DP=8 Prefill / Resident EP=8 Decode)

```bash
numactl --interleave=all python -m batchgen.launch_http_server \
    --model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --cache-dir /local/models/DeepSeek-V4.1-Flash-1214 \
    --gpu-arch hopper \
    --kv-dtype fp8 \
    --listen-port 10910 \
    --dist-init-addr 127.0.0.1:29510 \
    --world-size 8 --nnodes 1 --node-rank 0 \
    --decode-attention-tp 1 \
    --host-kv-cache-size 512 \
    --gpu-memory-frac 0.90 \
    --enable-cuda-graphs \
    --fast-init \
    --storage-path /local/storage/deepseek-v41-h200
```

Set `--decode-attention-tp 8` to switch decode attention from DP=8 to TP=8 while keeping resident EP=8 experts.

### 4.2 Native DSpark Speculative Decoding

The checkpoint bundles 3 native DSpark MTP layers (`dspark_block_size=5`, target capture layers `[37, 38, 39]`). Enable speculative decoding directly from the target checkpoint — do **not** pass `--speculative-draft-model`:

```bash
numactl --interleave=all python -m batchgen.launch_http_server \
    --model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --cache-dir /local/models/DeepSeek-V4.1-Flash-1214 \
    --gpu-arch hopper \
    --kv-dtype fp8 \
    --listen-port 10910 \
    --dist-init-addr 127.0.0.1:29510 \
    --world-size 8 --nnodes 1 --node-rank 0 \
    --decode-attention-tp 1 \
    --host-kv-cache-size 512 \
    --gpu-memory-frac 0.90 \
    --enable-cuda-graphs \
    --speculative-algorithm dspark \
    --speculative-num-tokens 5 \
    --fast-init \
    --storage-path /local/storage/deepseek-v41-h200-dspark
```

`--speculative-num-tokens` must be between `1` and `5` (`dspark_block_size`); larger values fail fast at argument validation.

Verify server readiness:

```bash
curl -s http://127.0.0.1:10910/health
```

Expect `{"status":"healthy"}`.

## 5. Multimodal Support & Boundaries

- **Images (supported)**: OpenAI-style chat messages with `text`, `image`, and `image_url` content parts (including inside `tool_result` blocks) are processed by the bundled image processor and encoded through the 32-layer `DeepSeekV41VisionTower` + `DeepSeekV41Aligner` during prefill (`max_image_tokens=1024`, `patch_size=14`, `downsample_ratio=3`).
- **Video (unsupported, fail-fast)**: Video content parts (such as `video` or `video_url`) are **not** supported and fail fast during chat input validation (`ValueError: Unsupported chat content part: ...`).

## 6. Known Constraints

- **Required flags**: `--gpu-arch hopper` and `--kv-dtype fp8` (or `float8` / `float8_e4m3fn`) must be passed explicitly; `server_args` defaults `--kv-dtype` to `bfloat16`, which `DeepSeekV41FlashBasicConfig` rejects.
- **Single-node only**: `--world-size 8 --nnodes 1` is required. Multi-node launches and `--distributed-weight-config` are rejected at layout planning.
- **Unsupported flags (fail-fast)**: `--prefill-moe-mode resident_ep`, `--enable-ep-with-offloading` / `--ep-offloading-ratio > 0`, `--decode-eplb-mode fixed`, `--pre-dequantize-weights`, `--debug-num-layers`, and `--enable-prefix-cache` are not supported on `deepseek_v41`.
- **Hardware scope**: For 8× RTX PRO 5000 (SM120) deployments, see [Deploy DeepSeek-V4.1-Flash on 8× RTX PRO 5000 (SM120)](deploy-deepseek-v4.1-sm120.md). Datacenter Blackwell (B200/B300, SM100/SM103) and H20 (SM90) support are tracked separately in the [support matrix](support-matrix.md).

## 7. Submit Jobs

Submit OpenAI-compatible Batch API jobs targeting `"model": "deepseek-ai/DeepSeek-V4.1-Flash-1214"` following the [Batch API Guide](batch-api-guide.md).
