# Deploy HY4-Flash (`tencent/Hy4-flash` & `tencent/Hy4-flash-FP8`) on 1×8 H20

`tencent/Hy4-flash` (BF16) and `tencent/Hy4-flash-FP8` (block-FP8, 128×128 E4M3 weights) are single-node 42-layer sparse Mixture-of-Experts (MoE) models (`hy_v4_flash`, ~12B active parameters, 512 routed experts top-16 + 1 shared expert per MoE layer) combining Multi-head Latent Attention (MLA), a compressed DeepSeek Sparse Attention (DSA) indexer (`index_topk=2048`, 12 DSA layers + 30 sliding-window attention layers with window 512), 4-channel iterative Hyper-Connections (iHC), Engram token-n-gram lookup tables, and clamped SwiGLU.

On a single 8× H20 node (Hopper `sm90a`), BatchGen serves both precisions with unified **DP=8 attention × EP=8 resident MoE** (`--prefill-attention-tp 1 --decode-attention-tp 1 --prefill-moe-mode resident_ep`) or weight-streamed DP prefill (`--prefill-moe-mode streamed`), a dual-region paged KV cache (42L BF16 or opt-in `fp8_ds_mla` MLA latent + 12L compressed FP8 DSA group index pages), refcounted prefix-shared compressed group pages for `--enable-prefix-cache`, whole-model decode CUDA graphs (`--enable-cuda-graph`), 27-layer ViT image multimodality, and native 5-layer DFly speculative decoding. For RTX PRO 5000 (`sm120`) deployments, see [HY4-Flash on 1×8 RTX PRO 5000 (SM120)](deploy-hy4-flash-sm120.md).

## 1. Prerequisites

- **Hardware**: 1 node × 8× NVIDIA H20 (96 GiB HBM each), Hopper (`sm90a`) architecture, and host RAM sized for the converted checkpoint (`~266 GiB` FP8 / `~408 GiB` BF16) plus `--host-kv-cache-size 512` (`512 GiB` Host KV).
- **Build**: Hopper (`sm90a`) build of `batchgen_kernels` with FlashAttention-3, FlashMLA, and DeepGEMM installed (`./scripts/install_deps.sh --all`). Install `pillow` in the serving Python environment if serving image multimodal requests (`image_url`).
- **Model ID & checkpoint**: pass `--model tencent/Hy4-flash-FP8` (or `--model tencent/Hy4-flash` for BF16), `--cache-dir`, and `--converted-ckpt-dir`.

## 2. Architecture & Serving Highlights

- **Unified single-node DP=8 × TP=1 × EP=8**: Each of the 8 H20 GPUs hosts one full attention replica (`tp=1`) and `64` resident routed experts (`512 / 8`). Keeping identical resident parallelism across prefill and decode eliminates phase-transition weight and KV resharding and avoids cross-GPU attention collectives.
- **FP8 & BF16 Hopper MoE kernels**:
  - `tencent/Hy4-flash-FP8` routes decode batches up to `B=1024` global tokens through DeepGEMM 3-D masked grouped FP8 GEMMs (`fp8_m_grouped_gemm_nt_masked`) with fused Triton gather-quant and clamped-SwiGLU-quant kernels, and chunked contiguous grouped FP8 GEMMs during prefill.
  - `tencent/Hy4-flash` (BF16) executes all `64` local experts per GPU on the Hopper persistent dual-tile TMA BF16 MoE kernel (`_ALIGN_TRITON_MAX_EXPERTS = 64`).
- **Tiled 32K prefill & refcounted prefix caching (`--enable-prefix-cache`)**: Prefill attention tiles `absorb_q -> sparse_mla_prefill -> finish_absorbed_with_sink` in `32,768`-row chunks (`21 GiB` workspace budget at `tp=1` for `131,072`-token prefill micro-batches, verified at `19.13 GiB` reserved peak on BF16 and `19.94 GiB` on FP8). During decode, immutable 256-token compressed group pages are refcounted and shared across prefix siblings so all `512` 64K-context requests decode concurrently in a single wave.
- **Whole-model decode CUDA graphs**: Dense and sparse decode graphs are captured prior to readiness with zero post-readiness compilations (`0` `[POST_READINESS]` events across all 8 ranks) and sync-free GPU-resident sampling (`temperature >= 0`).

## 3. Start the Server (1 × 8 H20)

### 3.1 `tencent/Hy4-flash-FP8` (Block-FP8, recommended)

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m batchgen.launch_http_server \
    --model tencent/Hy4-flash-FP8 \
    --cache-dir /shared/models/Hy4-flash-FP8 \
    --converted-ckpt-dir /shared/models/Hy4-flash-FP8-converted \
    --listen-port 10910 \
    --dist-init-addr 127.0.0.1:29510 \
    --world-size 8 --nnodes 1 --node-rank 0 \
    --prefill-attention-tp 1 \
    --prefill-moe-mode resident_ep \
    --decode-attention-tp 1 \
    --kv-dtype bf16 \
    --host-kv-cache-size 512 \
    --gpu-memory-frac 0.90 \
    --enable-prefix-cache \
    --max-model-len 73728 \
    --storage-path /shared/storage/hy4-flash-fp8
```

### 3.2 `tencent/Hy4-flash` (BF16)

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m batchgen.launch_http_server \
    --model tencent/Hy4-flash \
    --cache-dir /shared/models/Hy4-flash \
    --converted-ckpt-dir /shared/models/Hy4-flash-converted \
    --listen-port 10911 \
    --dist-init-addr 127.0.0.1:29511 \
    --world-size 8 --nnodes 1 --node-rank 0 \
    --prefill-attention-tp 1 \
    --prefill-moe-mode resident_ep \
    --decode-attention-tp 1 \
    --kv-dtype bf16 \
    --host-kv-cache-size 512 \
    --gpu-memory-frac 0.90 \
    --enable-prefix-cache \
    --max-model-len 73728 \
    --storage-path /shared/storage/hy4-flash-bf16
```

### 3.3 `tencent/Hy4-flash-FP8` with `streamed` Prefill, `fp8_ds_mla` KV, and CUDA Graphs

For workloads that benefit from `VmmArena` phase memory reuse and FP8 MLA KV compression (`--kv-dtype fp8_ds_mla`), launch with `--prefill-moe-mode streamed` and `--enable-cuda-graph`:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m batchgen.launch_http_server \
    --model tencent/Hy4-flash-FP8 \
    --cache-dir /shared/models/Hy4-flash-FP8 \
    --converted-ckpt-dir /shared/models/Hy4-flash-FP8-converted \
    --listen-port 10912 \
    --dist-init-addr 127.0.0.1:29512 \
    --world-size 8 --nnodes 1 --node-rank 0 \
    --prefill-attention-tp 1 \
    --decode-attention-tp 1 \
    --prefill-moe-mode streamed \
    --kv-dtype fp8_ds_mla \
    --enable-cuda-graph \
    --cuda-graph-max-bucket-size 128 \
    --cuda-graph-num-buckets 8 \
    --host-kv-cache-size 512 \
    --gpu-memory-frac 0.90 \
    --enable-prefix-cache \
    --max-model-len 73728 \
    --storage-path /shared/storage/hy4-flash-fp8-streamed
```

### 3.4 Native 5-Layer DFly Speculative Decoding & Image Multimodal Serving

- **Image multimodality**: enabled automatically when `pillow` is installed and the converted checkpoint includes the 27-layer ViT weights. Single- and multi-image OpenAI `image_url` prompts are supported with content-addressed image prefix-cache isolation. Video inputs (`video` / `video_url`) currently fail fast at request validation.
- **Native 5-layer DFly**: convert the checkpoint with `--load-dfly` (`python -m batchgen.models.hy.hy_v4_flash.convert_checkpoint --input-dir ... --output-dir ... --load-dfly`) and add `--speculative-algorithm dfly --speculative-num-tokens 5` to a `--kv-dtype bfloat16` launch (`fp8_ds_mla` + DFly fails fast at startup). Image prompts and DFly speculative decoding can be enabled together.

Notes:

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is recommended whenever `--enable-prefix-cache` is active at `131,072`-token prefill chunks.
- HY4-Flash supports single-node Hopper (`sm90` / `sm90a`) and RTX PRO (`sm120`, see [deploy-hy4-flash-sm120.md](deploy-hy4-flash-sm120.md)); Blackwell datacenter (`sm100` / `sm103`) and multi-node launches fail fast at preflight/layout planning.
- Verify readiness via `curl -s http://127.0.0.1:10910/health` (or the configured `--listen-port`; expects `{"status":"healthy"}`).

## 4. Submit Jobs

Submit OpenAI-compatible Batch API jobs targeting `"model": "tencent/Hy4-flash-FP8"` or `"model": "tencent/Hy4-flash"` per the [Batch API Guide](batch-api-guide.md). For standardized benchmark results and reproduction commands, see the [HY4-Flash release article](articles/2026-12-hy4-flash.md) and [`benchmarks/README.md`](../benchmarks/README.md).
