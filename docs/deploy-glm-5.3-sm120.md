# Deploy GLM-5.3-FP8 on 1×8 NVIDIA RTX PRO 5000 72GB Blackwell

This guide targets one node with eight GPUs (SM120, compute capability
`12.0`) and a deployment limit of 16,384 tokens per sequence.
`zai-org/GLM-5.3-FP8` is a 78-layer sparse mixture-of-experts (MoE) model
that combines multi-head latent attention (MLA) with a DeepSeek Sparse
Attention (DSA) indexer. It shares GLM-5.2's execution geometry. Use the
GLM-5.3 model identifier to select its dedicated tokenizer, chat template
and reasoning options.

## 1. Prerequisites

Use a matching SM120 build of `batchgen` and `batchgen_kernels` that includes
the entire prerequisite PR stack before running this configuration.

| Component | Required changes |
|-----------|------------------|
| Kernels | #990 adds block-FP8 GEMM, grouped MoE and sparse MLA. #1025 adds FP8 MQA for the indexer, configurable SwiGLU limits and tiled MLA. #1026 routes dense paged MLA decode to Triton. |
| Core | #1019 adds SM120 startup checks. #1038 releases GPU memory when switching between prefill and decode. |
| Model | #1024 selects the SM120 kernels for GLM-5.3. |

Budget about **704 GiB of host RAM** for the converted weights plus **256 GiB**
for the host KV cache (`--host-kv-cache-size 256`). Leave additional RAM for
the OS and workers. Increase the cache only if the host and container memory
limits allow it.

Use a dedicated host for `--fast-init`. It drops the host page cache, compacts
memory and uses shared-memory transparent huge pages to speed up allocation
and registration. Check that `shmem_enabled` is set to `always` or `within_size`
and that the server can write to `/proc/sys`. See the
[server flags reference](server-flags.md) for host setup.

## 2. Stage and convert the checkpoint

Download the official FP8 checkpoint from `zai-org/GLM-5.3`. If you already
have the complete checkpoint staged as `GLM-5.3-FP8`, start with conversion.
Keep the configuration, tokenizer, safetensors index and all referenced shards
together. Allow disk space for both the source and the converted weights.

```bash
huggingface-cli download zai-org/GLM-5.3 \
    --local-dir /shared/models/GLM-5.3-FP8

python -m batchgen.tools.convert_checkpoint \
    --input-dir /shared/models/GLM-5.3-FP8

python -m batchgen.tools.convert_checkpoint \
    --input-dir /shared/models/GLM-5.3-FP8 \
    --validate-only
```

After validation succeeds, point `--cache-dir` at the source directory and
`--converted-ckpt-dir` at its default output subdirectory, `converted_ckpt`.

## 3. How serving fits on SM120

- **Weights and experts.** The open-source SM120 Triton block-FP8 GEMM
  and grouped MoE kernels use native FP32 weight scales. GLM-5.3 uses
  unclamped SwiGLU for its experts.
- **Attention.** The SM120 DSA indexer stores FP8 keys. Sparse and dense
  MLA decode both keep the exact BF16 latent KV cache. Each token uses
  92,628 bytes across the two caches. The 78 layers store 576 BF16 values
  each (89,856 bytes), and the 21 layers that compute top-k each store
  128 key bytes and a 4-byte scale (2,772 bytes). The other layers reuse
  top-k selections.
- **GPU memory.** Use `--enable-ep-with-offloading --ep-offloading-ratio 0.75`
  to offload routed experts to host memory. Keep phase instances
  non-persistent by omitting `--persistent-phase-instances`. Releasing the
  previous phase's weights at each switch lets the active weights fit
  within the 72 GiB per GPU while preserving space for GPU KV pages.
- **Prefix reuse.** `--enable-prefix-cache` lets requests with a common
  prompt prefix reuse cached KV pages.

## 4. Start the server and check readiness

Use the following 1×8 configuration with the paths from section 2.

```bash
python -m batchgen.launch_http_server \
    --model zai-org/GLM-5.3-FP8 \
    --cache-dir /shared/models/GLM-5.3-FP8 \
    --converted-ckpt-dir /shared/models/GLM-5.3-FP8/converted_ckpt \
    --listen-ip 127.0.0.1 --listen-port 10900 \
    --world-size 8 --nnodes 1 --node-rank 0 \
    --gpu-arch blackwell \
    --enable-ep-with-offloading --ep-offloading-ratio 0.75 \
    --max-model-len 16384 \
    --host-kv-cache-size 256 \
    --kv-dtype bfloat16 \
    --gpu-memory-frac 0.85 \
    --fast-init \
    --enable-prefix-cache \
    --parse-thinking
```

From a second terminal on the same host, check readiness before submitting
a batch.

```bash
curl -s http://127.0.0.1:10900/health
```

Wait for `{"status":"healthy"}`.

## 5. Submit a thinking request

In each JSONL request body, set `model` to `zai-org/GLM-5.3-FP8` and choose
`low`, `high` or `max` (the default) for `reasoning_effort`. GLM-5.3 always
uses thinking and rejects `medium` and `enable_thinking=false`. Allow enough
completion tokens for both reasoning and the answer. With `--parse-thinking`,
read the reasoning from `message.reasoning_content` and the final answer
from `message.content`.

See the [Batch API guide](batch-api-guide.md) for upload and polling, and
the [GLM-5.3 H200 guide](deploy-glm-5.3-h200.md) for a JSONL example.

## 6. Related documentation

- [Support matrix](support-matrix.md)
- [DeepSeek-V4.1-Flash deployment on SM120](deploy-deepseek-v4.1-flash-sm120.md)
