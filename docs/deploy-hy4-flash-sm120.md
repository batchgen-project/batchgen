# Deploy HY4-Flash (`tencent/Hy4-flash` & `tencent/Hy4-flash-FP8`) on 1×8 RTX PRO 5000 (SM120)

`tencent/Hy4-flash` (BF16) and `tencent/Hy4-flash-FP8` (block-FP8, 128×128 E4M3 weights) are single-node 42-layer sparse Mixture-of-Experts (MoE) models (`hy_v4_flash`, ~12B active parameters, 512 routed experts top-16 + 1 shared expert per MoE layer) combining Multi-head Latent Attention (MLA), a compressed DeepSeek Sparse Attention (DSA) indexer (`index_topk=2048`, 12 DSA layers + 30 sliding-window attention layers with window 512), 4-channel iterative Hyper-Connections (iHC), Engram token-n-gram lookup tables, clamped SwiGLU, a 27-layer vision transformer (image multimodal), and 5 native DFly speculative decoding layers.

On a single `1×8 NVIDIA RTX PRO 5000` (`sm120`, 72 GiB GDDR7 PCIe per GPU) node, BatchGen serves `hy_v4_flash` using open-source SM120 Triton kernels with explicit opt-in FP8 MLA KV cache (`--kv-dtype fp8_ds_mla`), `VmmArena` phase memory handoff, decode CUDA graphs, image multimodal serving, and native 5-layer DFly speculative decoding (under BF16 KV).

> **Architecture scope:** HY4-Flash supports Hopper (`sm90` / `sm90a`) and RTX PRO (`sm120`). Blackwell datacenter (`sm100` / `sm103`) is currently postponed and fails fast at startup preflight. See the [GPU Architecture (SM) & Capability Matrix](support-matrix.md#gpu-architecture-sm--capability-matrix).

## 1. Prerequisites

- **Hardware**: 1 node × 8× NVIDIA RTX PRO 5000 (`sm120`, 72 GiB GDDR7 each), and host RAM sized for the converted checkpoint (`~266 GiB` FP8 / `~408 GiB` BF16) plus `--host-kv-cache-size` (e.g., `512 GiB` Host KV).
- **Software stack**: CUDA 12.8+ / 13.0, PyTorch `cu128` / `cu130`, FlashInfer (for SM120 attention backends), and the SM120 build of `batchgen_kernels`. Open-source SM120 Triton kernels handle block-FP8 grouped GEMM, sparse MLA decode, and compressed DSA indexer scoring with zero proprietary SM120 kernel dependencies.
- **Multimodal dependency**: install `pillow` in the serving Python environment when serving image requests (`image_url`).
- **Model ID & checkpoint**: pass `--model tencent/Hy4-flash-FP8` (or `--model tencent/Hy4-flash` for BF16), `--cache-dir`, and `--converted-ckpt-dir`.

## 2. Key Serving Options on SM120

- **KV cache precision (`--kv-dtype`)**:
  - `--kv-dtype fp8_ds_mla` (recommended for high-concurrency 72 GiB PCIe deployments): explicit opt-in FP8 MLA KV cache (`656 B/token` vs `1,152 B/token` in BF16), expanding GPU KV capacity on 72 GiB cards.
  - `--kv-dtype bfloat16` (or `bf16`, default): lossless BF16 MLA KV cache; **required** when enabling native DFly speculative decoding.
- **Prefill MoE mode (`--prefill-moe-mode`)**:
  - `streamed` (default): per-rank DP prefill (`--prefill-attention-tp 1 --prefill-moe-ep 1`) with weight streaming and `VmmArena` virtual-memory handoff between prefill and decode phases.
  - `resident_ep`: unified DP=8 attention × EP=8 resident MoE across both prefill and decode (`--prefill-attention-tp 1 --decode-attention-tp 1`), avoiding phase-transition weight resharding.
- **Whole-model decode CUDA graphs**: enable explicitly via `--enable-cuda-graph --cuda-graph-max-bucket-size 128 --cuda-graph-num-buckets 8`. Graphs are captured prior to readiness with zero post-readiness compilations.
- **Single-node world sizes**: `1`, `2`, `4`, or `8` GPUs. On dual-socket PCIe hosts, you can also run two isolated 4-GPU replicas (`--world-size 4` pinned to one NUMA node each) or configure multi-DP-island layouts when isolating PCIe traffic across NUMA domains.

## 3. Start the Server (1 × 8 SM120)

### 3.1 `tencent/Hy4-flash-FP8` — High-Concurrency FP8 KV + CUDA Graphs (Text & Image)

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
    --storage-path /shared/storage/hy4-flash-fp8-sm120
```

### 3.2 `tencent/Hy4-flash-FP8` — Native 5-Layer DFly Speculative Decoding (BF16 KV)

1. Convert the checkpoint with `--load-dfly` enabled (checkpoints whose `config.json` omits `dfly_intermediate_size` automatically default to `3 * hidden_size = 9216`):

```bash
python -m batchgen.models.hy.hy_v4_flash.convert_checkpoint \
    --input-dir /shared/models/Hy4-flash-FP8 \
    --output-dir /shared/models/Hy4-flash-FP8-dfly-converted \
    --load-dfly
```

2. Launch with `--kv-dtype bfloat16` and `--speculative-algorithm dfly --speculative-num-tokens 5`:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m batchgen.launch_http_server \
    --model tencent/Hy4-flash-FP8 \
    --cache-dir /shared/models/Hy4-flash-FP8 \
    --converted-ckpt-dir /shared/models/Hy4-flash-FP8-dfly-converted \
    --listen-port 10911 \
    --dist-init-addr 127.0.0.1:29511 \
    --world-size 8 --nnodes 1 --node-rank 0 \
    --prefill-attention-tp 1 \
    --decode-attention-tp 1 \
    --prefill-moe-mode resident_ep \
    --kv-dtype bfloat16 \
    --enable-cuda-graph \
    --cuda-graph-max-bucket-size 128 \
    --cuda-graph-num-buckets 8 \
    --speculative-algorithm dfly \
    --speculative-num-tokens 5 \
    --host-kv-cache-size 512 \
    --gpu-memory-frac 0.90 \
    --enable-prefix-cache \
    --max-model-len 73728 \
    --storage-path /shared/storage/hy4-flash-fp8-sm120-dfly
```

Verify readiness via `curl -s http://127.0.0.1:10910/health` (expects `{"status":"healthy"}`).

## 4. Multimodal (Image) Support & Limitations

- **Supported**: single-image and multi-image OpenAI-compatible `image_url` message content parts via the checkpoint's 27-layer ViT (`BF16` vision weights) and 3D interleaved MRoPE (`mrope_section=[12, 10, 10]`). Image payloads are content-addressed in the prefix cache so distinct images with identical text prompts never alias.
- **Not yet supported (fail-fast)**: `video` and `video_url` inputs. While the released HY4-Flash checkpoint defines video special tokens and temporal MRoPE axes, BatchGen currently scopes multimodal serving to images and fails fast on video requests instead of silently dropping frames.

## 5. Native 5-Layer DFly Constraints

- DFly requires `--kv-dtype bfloat16` (or `bf16`); combining `--speculative-algorithm dfly` with `--kv-dtype fp8_ds_mla` fails fast at startup.
- Verify CUDA graphs (`W=6` for `--speculative-num-tokens 5`) are captured before readiness for both dense and sparse attention regimes, with atomic per-sequence rollback across primary MLA KV, sliding-window state, and compressed DSA group pages.
- Image multimodal inputs can be combined with DFly speculative decoding in the same server instance.

## 6. Related Guides

- [HY4-Flash on 1×8 H20 (Hopper)](deploy-hy4-flash-h20.md)
- [BatchGen Support Matrix](support-matrix.md)
- [Server Flags Reference](server-flags.md)
- [Batch API Guide](batch-api-guide.md)
