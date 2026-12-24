# Deploy DeepSeek-V4.1-Flash (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) on 1×8 H200

`deepseek-ai/DeepSeek-V4.1-Flash-1214` (`deepseek_v41`) is a 40-layer sparse Mixture-of-Experts (MoE) model with 384 routed experts (top-6) plus 1 shared expert per layer (`hidden_size=5120`, `moe_intermediate_size=2304`, `num_attention_heads=64`, `head_dim=512`), 4-channel Hyper-Connections, 2 Engram n-gram embedding layers (`layers.1`, `layers.14`), a 32-layer Vision Transformer (`vision.py`) with a 3×3 aligner for image inputs, Compressed Sparse Attention v2 (CSA2) with FP8 KV cache, and 3 native DSpark multi-token prediction draft layers (`128` routed experts, top-3, `dspark_block_size=5`).

On a single 8× H200 node (Hopper `sm90a`), BatchGen loads the native Hugging Face MXFP8/MXFP4 checkpoint directly without offline conversion and serves offline batches with **DP=8 batched varlen prefill** (DeepGEMM grouped FP8 MoE + DeepGEMM `fp8_mqa_logits` sparse indexer + tiled FlashMLA V4), **page-level prefix caching** (`--enable-prefix-cache` with per-page CSA2 side-state and refcounted shared pages), **resident EP=8 decode** (either `--decode-attention-tp 1` for maximum batch throughput or `--decode-attention-tp 8` for minimum single-batch decode step latency), and pre-readiness whole-model decode CUDA graphs (`0` post-readiness compiles or captures).

## 1. Prerequisites

- **Hardware**: 1 node × 8× NVIDIA H200 (141 GiB HBM each, NVLink), Hopper (`sm90a`) architecture, and host RAM sized for the direct-loaded parameter store (`~478 GiB`) plus Host KV cache (`--host-kv-cache-size 450`, or larger if RAM permits).
- **Build**: Hopper (`sm90a`) installation of BatchGen (`batchgen` + `batchgen_kernels`, `./scripts/install_deps.sh --all`) with CUDA 13.0 / PyTorch, DeepGEMM, FlashMLA, FlashInfer, `libucx`, and the AOT `batchgen_kernels.moe._C_marlin_grouped_gemm` extension.
- **Model identifier**: pass `--model deepseek-ai/DeepSeek-V4.1-Flash-1214` (aliases `DeepSeek-V4.1-Flash` and `deepseek_v41` are also accepted).

## 2. Stage the Checkpoint (No Conversion Required)

Download or stage the native Hugging Face checkpoint onto fast storage:

```bash
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --local-dir /shared/models/DeepSeek-V4.1-Flash-1214
```

`DeepSeek-V4.1-Flash-1214` declares `requires_converted_ckpt=False` — do **not** run `batchgen.tools.convert_checkpoint`. At startup, `DeepSeekV41FlashParameterServer` validates `model.safetensors.index.json`, loads the native MXFP8 dense projections, packed MXFP4 routed experts, BF16 embeddings/norms/vision weights, and FP32 router/HC tensors into shared host memory, and publishes them to all 8 workers. (`--converted-ckpt-dir` in the launch commands below is passed only as an empty directory placeholder required by the shared CLI parser and is not read during model loading.)

## 3. Architecture & Serving Highlights on Hopper (1×8 H200)

- **Batched varlen prefill with Hopper DeepGEMM acceleration**:
  - **MoE prefill**: Converts MXFP4 routed expert weights to `128×128` blockwise FP8 on the fly per layer and executes Hopper DeepGEMM contiguous grouped FP8 GEMMs (`recipe=(1, 128, 128)`), reusing the layer's FP8 buffer across 16K token sub-chunks and releasing it immediately after each layer.
  - **Sparse indexer & FlashMLA V4 attention**: Uses Hopper DeepGEMM `fp8_mqa_logits` over 68-byte packed indexer keys, tiled FlashMLA V4 prefill, and in-place rotary / early tensor release to bound peak prefill workspace memory.
  - **Prefix caching (`--enable-prefix-cache`)**: Stores CSA2 compressed KV side-state per page with refcounted shared-page isolation and an O(1) circular cursor in `HostPrefixCacheCoordinator`, enabling cold-start in-wave and cross-wave prefix reuse up to 64K+ context lengths with verified greedy parity.
- **Resident EP=8 decode & pre-readiness CUDA graphs**:
  - Each GPU holds `48` resident routed experts (`384 / 8`) and captures whole-model decode CUDA graphs prior to readiness across buckets `1..128` (`0` post-readiness compilations or graph captures across all 8 ranks).
  - Use `--decode-attention-tp 1` (default) for highest offline batch throughput, or `--decode-attention-tp 8` for lowest single-batch step latency (and with native DSpark speculative decoding).

## 4. Start the Server (1×8 H200)

### 4.1 High-Throughput Offline Batch Serving with Prefix Caching (Recommended)

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1

python -m batchgen.launch_http_server \
    --model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --cache-dir /shared/models/DeepSeek-V4.1-Flash-1214 \
    --converted-ckpt-dir /shared/converted/deepseek-v41-flash \
    --listen-ip 127.0.0.1 \
    --listen-port 10900 \
    --world-size 8 --nnodes 1 --node-rank 0 \
    --gpu-arch hopper \
    --kv-dtype float8_e4m3fn \
    --fast-init \
    --max-model-len 73728 \
    --host-kv-cache-size 450 \
    --gpu-memory-frac 0.85 \
    --enable-prefix-cache \
    --storage-path /shared/storage/deepseek-v41-flash
```

### 4.2 Low-Latency TP=8 Decode & Native DSpark Speculative Decoding

For latency-sensitive single-batch decoding, pass `--decode-attention-tp 8`. To also enable native DSpark speculative decoding (using the 3 bundled draft layers; do **not** pass `--speculative-draft-model`), add `--speculative-algorithm dspark --speculative-num-tokens 5`:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1

python -m batchgen.launch_http_server \
    --model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --cache-dir /shared/models/DeepSeek-V4.1-Flash-1214 \
    --converted-ckpt-dir /shared/converted/deepseek-v41-flash \
    --listen-ip 127.0.0.1 \
    --listen-port 10900 \
    --world-size 8 --nnodes 1 --node-rank 0 \
    --gpu-arch hopper \
    --kv-dtype float8_e4m3fn \
    --fast-init \
    --decode-attention-tp 8 \
    --max-model-len 16384 \
    --host-kv-cache-size 128 \
    --gpu-memory-frac 0.85 \
    --speculative-algorithm dspark \
    --speculative-num-tokens 5 \
    --storage-path /shared/storage/deepseek-v41-flash-dspark
```

Verify server readiness:

```bash
curl -s http://127.0.0.1:10900/health
```

Expect `{"status":"healthy"}`.

## 5. Submit Batch Jobs & Reproduce Benchmarks

Submit OpenAI-compatible Batch API jobs targeting `"model": "deepseek-ai/DeepSeek-V4.1-Flash-1214"` per the [Batch API Guide](batch-api-guide.md). For standardized 4-suite BCT results and reproduction commands, see the [DeepSeek-V4.1-Flash-1214 release article](articles/2026-12-deepseek-v4.1-flash-1214.md) and [`benchmarks/README.md`](../benchmarks/README.md). For Blackwell SM120 (`1×8 RTX PRO 5000`) serving instructions, see [docs/deploy-deepseek-v4.1-flash-sm120.md](deploy-deepseek-v4.1-flash-sm120.md).
