# Deploy DeepSeek-V4.1-Flash (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) on 8× RTX PRO 5000 (SM120)

`deepseek-ai/DeepSeek-V4.1-Flash-1214` (`deepseek_v41`) is a 40-layer sparse Mixture-of-Experts (MoE) model with 384 routed experts (top-6) plus 1 shared expert, 4-channel Hyper-Connections, 2 Engram n-gram layers, a 32-layer Vision Transformer (`vision.py`) for image inputs, Compressed Sparse Attention v2 (CSA2) with FP8 KV cache (1,048,576-token context), and 3 native DSpark speculative decoding layers.

On a single **8× NVIDIA RTX PRO 5000** node (Blackwell workstation/PCIe, `sm120`), BatchGen loads the native Hugging Face safetensors checkpoint directly (no conversion step) and serves it with **streamed DP=8 prefill**, **resident EP=8 decode** (`--decode-attention-tp 1` or `8`), **FlashInfer SM12x MXFP8×MXFP4 MoE kernels**, **PCIe IPC all-reduce** for TP=8 decode attention, **whole-model decode CUDA graphs**, **image multimodal inputs**, and optional **native DSpark speculative decoding**.

## 1. Prerequisites

- **Hardware**: 1 node × 8× NVIDIA RTX PRO 5000 (SM120, PCIe).
- **Host RAM**: Size host memory for the shared host-weight envelope plus `--host-kv-cache-size` and OS headroom:
  - **Shared host weights (`665.44 GiB`)**: `475.26 GiB` native checkpoint tensors + `188.83 GiB` pinned Engram embedding tables + `1.34 GiB` BF16 `wo_a` output-projection expansion.
  - **CSA2 FP8 Host KV cache**: each sequence consumes `2.58 MiB` fixed for the 40-layer, 128-token sliding window plus `24 KiB` for the compressor tail, and grows linearly by **`890 B/token`** (`720 B/tok` compressed KV + `170 B/tok` sparse indexer) — `58.23 MiB` per 64K-token sequence or `892.60 MiB` per 1M-token sequence.
- **Build & dependencies**: SM120-compatible BatchGen environment with `flashinfer` (providing SM12x MXFP8×MXFP4 MoE kernels and `PcieIpcAllReduceWorkspace`), `libucx`, and `batchgen_kernels` installed (`./scripts/install_deps.sh --all`).
- **Model identifier**: pass `--model deepseek-ai/DeepSeek-V4.1-Flash-1214` (aliases `DeepSeek-V4.1-Flash` and `deepseek_v41` are also accepted).

## 2. Stage the Checkpoint (No Conversion Required)

Download or stage the native Hugging Face checkpoint to fast local NVMe storage on the node:

```bash
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --local-dir /local/models/DeepSeek-V4.1-Flash-1214
```

`DeepSeek-V4.1-Flash-1214` declares `requires_converted_ckpt=False` — skip `batchgen.tools.convert_checkpoint`. At startup, `DeepSeekV41FlashParameterServer` reads the native `.safetensors` shards directly, validates every tensor name, shape, and dtype against the release contract, expands `wo_a` into a temporary staging file, and publishes shared host memory across all 8 workers.

## 3. Architecture & Serving Highlights on SM120

- **Native MXFP8 × MXFP4 MoE on SM120**: Routed experts run on FlashInfer's SM12x MXFP8×MXFP4 fused MoE backend with pre-packed `[up, gate]` weights, transposed UE8M0 scale layouts (`[E, K//128, 4*N]`), and clamped SwiGLU (`swiglu_limit=10.0`). Dense MXFP8 projections use pre-swizzled block scales.
- **Streamed DP=8 prefill -> Resident EP=8 decode**:
  - **Prefill** runs replicated DP=8 attention with streamed MoE layers (`--prefill-moe-mode streamed`, default), avoiding cross-GPU PCIe expert exchanges during prefill.
  - **Decode** keeps `48` backbone experts and `16` DSpark experts resident per GPU (`EP=8`), paired with either `--decode-attention-tp 1` (DP=8 attention, zero attention all-reduce) or `--decode-attention-tp 8` (TP=8 attention).
- **PCIe IPC TP=8 collectives**: When `--decode-attention-tp 8` is selected on SM120, BatchGen prepares FlashInfer's `PcieIpcAllReduceWorkspace` across the captured decode graph widths for low-overhead PCIe all-reduce, falling back with a warning to `PyNccl` if the workspace is unavailable.
- **Whole-model decode CUDA graphs**: Required and captured before server readiness (`--enable-cuda-graphs`).

## 4. Prepare the Host & Start the Server

Verify host cleanliness and transparent hugepage configuration before launch. On multi-socket PCIe hosts, run under `numactl --interleave=all` so the `665.44 GiB` shared weight pool and Host KV cache are balanced across NUMA domains.

### 4.1 Standard Decoding (DP=8 Prefill / Resident EP=8 Decode)

```bash
numactl --interleave=all python -m batchgen.launch_http_server \
    --model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --cache-dir /local/models/DeepSeek-V4.1-Flash-1214 \
    --gpu-arch blackwell \
    --kv-dtype fp8 \
    --listen-port 10910 \
    --dist-init-addr 127.0.0.1:29510 \
    --world-size 8 --nnodes 1 --node-rank 0 \
    --decode-attention-tp 1 \
    --host-kv-cache-size 512 \
    --gpu-memory-frac 0.90 \
    --enable-cuda-graphs \
    --fast-init \
    --storage-path /local/storage/deepseek-v41-sm120
```

Pass `--decode-attention-tp 8` for latency-oriented TP=8 decode attention over PCIe IPC.

### 4.2 Native DSpark Speculative Decoding

Enable the bundled 3-layer DSpark speculative decoder (`dspark_block_size=5`, target layers `[37, 38, 39]`) directly from the target checkpoint without `--speculative-draft-model`:

```bash
numactl --interleave=all python -m batchgen.launch_http_server \
    --model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --cache-dir /local/models/DeepSeek-V4.1-Flash-1214 \
    --gpu-arch blackwell \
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
    --storage-path /local/storage/deepseek-v41-sm120-dspark
```

Verify readiness via:

```bash
curl -s http://127.0.0.1:10910/health
```

Expect `{"status":"healthy"}`.

## 5. Multimodal Support & Boundaries

- **Images (supported)**: OpenAI-style chat messages with `text`, `image`, and `image_url` content parts (including inside `tool_result` blocks) run through the bundled image processor and 32-layer `DeepSeekV41VisionTower` + `DeepSeekV41Aligner` during prefill (`max_image_tokens=1024`, `patch_size=14`, `downsample_ratio=3`).
- **Video (unsupported, fail-fast)**: Video content parts (such as `video` or `video_url`) are rejected fail-fast during request validation (`ValueError: Unsupported chat content part: ...`).

## 6. Known Constraints

- **Required flags**: `--gpu-arch blackwell` and `--kv-dtype fp8` (or `float8` / `float8_e4m3fn`) are mandatory on RTX PRO 5000. Passing `--gpu-arch hopper` or leaving `--kv-dtype` at its `bfloat16` default fails fast at initialization.
- **Single-node only**: `--world-size 8 --nnodes 1` is required. Multi-node launches and `--distributed-weight-config` are rejected at layout planning.
- **Unsupported flags (fail-fast)**: `--prefill-moe-mode resident_ep`, `--enable-ep-with-offloading` / `--ep-offloading-ratio > 0`, `--decode-eplb-mode fixed`, `--pre-dequantize-weights`, `--debug-num-layers`, and `--enable-prefix-cache` are not supported on `deepseek_v41`.
- **Hardware scope**: For 8× H200 (Hopper `sm90a`) deployments, see [Deploy DeepSeek-V4.1-Flash on 8× H200](deploy-deepseek-v4.1-h200.md). Datacenter Blackwell (B200/B300, SM100/SM103) and H20 (SM90) support are tracked separately in the [support matrix](support-matrix.md).

## 7. Submit Jobs

Submit OpenAI-compatible Batch API jobs targeting `"model": "deepseek-ai/DeepSeek-V4.1-Flash-1214"` per the [Batch API Guide](batch-api-guide.md).
