# Deploy DeepSeek-V4.1-Flash-1214 (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) on 1×8 Blackwell SM120 (RTX PRO 5000)

`deepseek-ai/DeepSeek-V4.1-Flash-1214` (`deepseek_v41`) is a 40-layer sparse Mixture-of-Experts (MoE) model with 384 routed MXFP4 experts (top-6) plus 1 shared expert per layer (`hidden_size=5120`, `moe_intermediate_size=2304`, `num_attention_heads=64`, `head_dim=512`), MXFP8 dense projections, 4-channel Hyper-Connections, 2 Engram n-gram embedding layers (`layers.1`, `layers.14`), a 32-layer Vision Transformer (`vision.py`) with a 3×3 aligner for image inputs, Compressed Sparse Attention v2 (CSA2) with FP8 KV cache, and 3 native DSpark multi-token prediction draft layers (`128` routed experts, top-3, `dspark_block_size=5`).

On a single 8-GPU Blackwell workstation (`1×8 RTX PRO 5000`, compute capability `12.0` / `sm120`), BatchGen loads the native Hugging Face MXFP8/MXFP4 checkpoint directly without offline conversion and executes native SM120 FP4/MXFP8 compute kernels without dequantizing routed expert weights to BF16/FP16.

> **Scope in `v1.1.4`:** SM120 (`1×8 RTX PRO 5000`) coverage in `v1.1.4` includes single-batch decode serving (`--decode-attention-tp 8`), 32-layer ViT multimodal inputs, and native DSpark speculative decoding (`--speculative-algorithm dspark --speculative-num-tokens 5`). Standardized 4-suite offline BCT replays in `v1.1.4` target `1×8 H200` (`sm90a`; see [docs/deploy-deepseek-v4.1-flash-h200.md](deploy-deepseek-v4.1-flash-h200.md)).

## 1. Prerequisites

- **Hardware**: 1 node × 8× NVIDIA Blackwell SM120 GPUs (e.g. `1×8 RTX PRO 5000`, compute capability `12.0`), with host RAM sized for the direct-loaded parameter store (`~478 GiB`) plus Host KV cache (`--host-kv-cache-size 128`, or larger if RAM permits).
- **Build**: Blackwell SM120 (`sm120`) installation of BatchGen (`batchgen` + `batchgen_kernels`, `./scripts/install_deps.sh --all`) with CUDA 13.0 / PyTorch, FlashInfer (`flashinfer.fused_moe.cute_dsl.blackwell_sm12x` CuTe-DSL MXFP8×MXFP4 MoE kernels, FlashInfer MXFP8 dense GEMM, and `flashinfer.comm.PcieIpcAllReduceWorkspace`), and `libucx`.
- **Model identifier**: pass `--model deepseek-ai/DeepSeek-V4.1-Flash-1214` (aliases `DeepSeek-V4.1-Flash` and `deepseek_v41` are also accepted).
- **Architecture flag**: pass `--gpu-arch blackwell` (or omit `--gpu-arch`; `detect_gpu_arch()` automatically maps compute capability `12.0` to `blackwell`).

## 2. Stage the Checkpoint (No Conversion Required)

Download or stage the native Hugging Face checkpoint onto fast local or shared storage:

```bash
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --local-dir /shared/models/DeepSeek-V4.1-Flash-1214
```

`DeepSeek-V4.1-Flash-1214` declares `requires_converted_ckpt=False` — do **not** run `batchgen.tools.convert_checkpoint`. At startup, `DeepSeekV41FlashParameterServer` validates `model.safetensors.index.json`, loads the native MXFP8 dense projections, packed MXFP4 routed experts, BF16 embeddings/norms/vision weights, and FP32 router/HC tensors into shared host memory, and publishes them to all 8 workers. (`--converted-ckpt-dir` in the launch commands below is passed only as an empty directory placeholder required by the shared CLI parser and is not read during model loading.)

## 3. Architecture & Serving Highlights on Blackwell SM120

- **Native SM120 MXFP8×MXFP4 MoE**: Routes experts directly through FlashInfer's Blackwell SM12x CuTe-DSL kernels (`moe_mxfp8_mxfp4_fc1_act_q1`, `moe_mxfp8_mxfp4_fc2_finalize`, `moe_mxfp8_q0_route_triton`) with resident EP=8 (`48` routed experts per GPU) and no BF16/FP16 dequantization fallback.
- **Native SM120 MXFP8 Dense Projections**: Uses Triton UE8M0 swizzled activation quantization (`dsv41_act_quant_fp8_ue8m0_swizzled` and `dsv41_swiglu_clamp_quant_fp8_ue8m0` with `swizzle=True`) paired with FlashInfer's packed MXFP8 GEMM backend.
- **PCIe IPC TP=8 Collectives**: Prewarms FlashInfer `PcieIpcAllReduceWorkspace` across captured CUDA graph widths for low-latency TP=8 decode on PCIe-connected 8-GPU workstations without NVLink (falling back cleanly to `PyNccl` with a warning if the PCIe IPC workspace is unavailable).
- **Pre-readiness Whole-Model Decode CUDA Graphs**: Captures decode graphs before readiness (`0` post-readiness compiles or captures across all 8 ranks) and supports 32-layer ViT image inputs as well as native 3-layer DSpark speculative decoding.

## 4. Start the Server (1×8 Blackwell SM120)

### 4.1 Low-Latency TP=8 + EP=8 Serving (Text & 32-Layer ViT Multimodal)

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
    --gpu-arch blackwell \
    --kv-dtype float8_e4m3fn \
    --fast-init \
    --decode-attention-tp 8 \
    --max-model-len 16384 \
    --host-kv-cache-size 128 \
    --gpu-memory-frac 0.85 \
    --enable-prefix-cache \
    --storage-path /shared/storage/deepseek-v41-flash-sm120
```

### 4.2 Native DSpark Speculative Decoding (`K=5`)

To enable native DSpark speculative decoding using the 3 bundled draft layers (do **not** pass `--speculative-draft-model`), add `--speculative-algorithm dspark --speculative-num-tokens 5`:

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
    --gpu-arch blackwell \
    --kv-dtype float8_e4m3fn \
    --fast-init \
    --decode-attention-tp 8 \
    --max-model-len 16384 \
    --host-kv-cache-size 128 \
    --gpu-memory-frac 0.85 \
    --speculative-algorithm dspark \
    --speculative-num-tokens 5 \
    --storage-path /shared/storage/deepseek-v41-flash-sm120-dspark
```

Verify server readiness:

```bash
curl -s http://127.0.0.1:10900/health
```

Expect `{"status":"healthy"}`.

## 5. Related Documentation

- DeepSeek-V4.1-Flash-1214 Release Article: [docs/articles/2026-12-deepseek-v4.1-flash-1214.md](articles/2026-12-deepseek-v4.1-flash-1214.md)
- DeepSeek-V4.1-Flash-1214 H200 Deployment Guide: [docs/deploy-deepseek-v4.1-flash-h200.md](deploy-deepseek-v4.1-flash-h200.md)
- Support Matrix: [docs/support-matrix.md](support-matrix.md)
- Batch API Guide: [docs/batch-api-guide.md](batch-api-guide.md)
- Server Flags Reference: [docs/server-flags.md](server-flags.md)
