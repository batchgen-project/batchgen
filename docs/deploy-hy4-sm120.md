# Deploy HY4-A49B (`tencent/Hy4-FP8`) on 16× NVIDIA RTX PRO 5000 72GB Blackwell

BatchGen serves the 78-layer `tencent/Hy4-FP8` checkpoint on 16× NVIDIA RTX PRO 5000 72GB Blackwell (`SM120`, compute capability `12.0`). Use one 16-GPU host (`1×16`) or two 8-GPU hosts (`2×8`). Both use `DP=2 × TP=8 × EP=16` for prefill and decode. Four 8-GPU hosts (`4×8`) are also supported.

## 1. Prerequisites and capacity

**Single-node `1×8` is unsupported.** BatchGen rejects it at startup. The K3 capacity check compares exact resident weight bytes with available device memory. The checkpoint totals about 732 GiB, but dividing that total by the GPU count understates residency. Each attention group needs a copy of the non-expert weights, and only the routed experts are partitioned across the full expert-parallel group.

| Nodes × GPUs | Attention layout | Routed experts per GPU per MoE layer | Resident weights per GPU |
| --- | --- | --- | --- |
| `1×8` | DP=1 × TP=8 | 32 of 256 (EP=8) | ~94.8 GiB |
| `1×16` or `2×8` | DP=2 × TP=8 | 16 of 256 (EP=16) | ~51.4 GiB |

At EP=8, the attention and other non-expert weights plus one eighth of the routed experts exceed the 72 GiB device memory budget before any KV allocation. Reducing the context length cannot make this layout fit. At EP=16, the smaller expert shard leaves room for GPU KV cache, activations and whole-model decode CUDA graphs.

Use matching SM120 builds of `batchgen` and `batchgen_kernels` on every host. The examples require a build containing the following prerequisite PRs:

- #990, #1019, #1025, #1026 and #1027 provide the SM120 kernels, startup checks, MLA decode and HY4-A49B model dispatch.
- #1037 and #1038 handle group completion delivery and GPU memory release between phases.
- **#1039 is required for single-node `1×16` with `--enable-prefix-cache`.** It preserves the placement of sequences within replicated attention groups during prefill.

Budget host RAM on each node for the converted weights, runtime overhead and host KV cache. The examples reserve 256 GiB per node for host KV. Adjust `--host-kv-cache-size` to fit the RAM remaining after loading the weights.

## 2. SM120 architecture and serving

- **Block-FP8 compute.** The open-source Triton kernels `sm120_fp8_gemm` and `sm120_fp8_moe` run block-FP8 projections and grouped MoE operations. The MoE kernel applies the checkpoint's `swiglu_limit`.
- **Dense and sparse decode.** Multi-head Latent Attention (MLA) uses dense BF16 decode through 2,048 tokens. For longer contexts the SM120 DeepSeek Sparse Attention (DSA) indexer selects the top 2,048 positions for sparse BF16 MLA.
- **Dual-region KV cache (K7).** Keep `--kv-dtype bfloat16` to preserve the exact BF16 MLA latent KV for all 78 layers. A separate region holds FP8 sparse-indexer keys and their scales for 21 full indexers. The other 57 layers reuse those indexers.
- **Uniform parallel layout (K5).** With `--prefill-attention-tp 8 --decode-attention-tp 8 --prefill-moe-mode resident_ep`, both phases use two data-parallel attention replicas of eight GPUs each and one 16-GPU expert group. Both phases use NCCL collectives on PCIe and keep the same expert shards resident.

> **Do not pass `--enable-cuda-graph`.** On SM120, `resident_ep` automatically captures whole-model decode CUDA graphs for both dense and sparse execution before the server reports readiness (K1). Enabling the legacy flag raises `NotImplementedError` during HY4 host construction. Some builds reject the flag earlier with `UnsupportedCudaGraphFlagError`.

## 3. Stage and convert the checkpoint

Run once on shared storage, or copy both the source and converted directories to the same paths on every host. Allow space for both copies.

```bash
hf download tencent/Hy4-FP8 --local-dir /shared/models/Hy4-FP8

python -m batchgen.tools.convert_checkpoint \
    --input-dir /shared/models/Hy4-FP8

python -m batchgen.tools.convert_checkpoint \
    --input-dir /shared/models/Hy4-FP8 --validate-only
```

The converter writes to `converted_ckpt` inside the input directory by default. Wait for validation to succeed before starting any node.

## 4. Start the server

### 4.1 Single node (1×16)

Expose all 16 GPUs to one launcher. This example enables prefix caching and requires #1039.

```bash
python -m batchgen.launch_http_server \
    --model tencent/Hy4-FP8 \
    --cache-dir /shared/models/Hy4-FP8 \
    --converted-ckpt-dir /shared/models/Hy4-FP8/converted_ckpt \
    --listen-ip 127.0.0.1 --listen-port 10900 \
    --world-size 16 --nnodes 1 --node-rank 0 \
    --gpu-arch blackwell \
    --prefill-attention-tp 8 --decode-attention-tp 8 \
    --prefill-moe-mode resident_ep \
    --kv-dtype bfloat16 --host-kv-cache-size 256 \
    --gpu-memory-frac 0.85 --max-model-len 16384 \
    --fast-init --enable-prefix-cache \
    --storage-path /shared/storage/hy4-fp8
```

### 4.2 Two nodes (2×8)

Set `MASTER_IP` on both hosts to node 0's address on the inter-node network. Ensure both hosts can reach port 12355 and communicate over NCCL. Define this Bash function on both hosts. It takes the node rank as its only argument.

```bash
launch_hy4() {
    local RANK=${1:?Supply the node rank}
    python -m batchgen.launch_http_server \
        --model tencent/Hy4-FP8 \
        --cache-dir /shared/models/Hy4-FP8 \
        --converted-ckpt-dir /shared/models/Hy4-FP8/converted_ckpt \
        --listen-ip 127.0.0.1 --listen-port 10900 \
        --world-size 16 --nnodes 2 --node-rank ${RANK} \
        --dist-init-addr ${MASTER_IP}:12355 \
        --gpu-arch blackwell \
        --prefill-attention-tp 8 --decode-attention-tp 8 \
        --prefill-moe-mode resident_ep \
        --kv-dtype bfloat16 --host-kv-cache-size 256 \
        --gpu-memory-frac 0.85 --max-model-len 16384 \
        --fast-init --enable-prefix-cache \
        --storage-path /shared/storage/hy4-fp8
}
```

Start the worker on node 1 first (`--node-rank 1`):

```bash
launch_hy4 1
```

Then start the master on node 0 (`--node-rank 0`):

```bash
launch_hy4 0
```

For **4×8** (32 GPUs, `DP=4 × TP=8 × EP=32`), use `--world-size 32 --nnodes 4 --node-rank ${RANK}` in the function. Run `launch_hy4 1`, `launch_hy4 2` and `launch_hy4 3` on the corresponding workers before `launch_hy4 0` on the master.

### 4.3 Check readiness

On node 0, run:

```bash
curl -s http://127.0.0.1:10900/health
```

Wait for `{"status":"healthy"}` before submitting jobs.

## 5. Related documentation

- [HY4-A49B overview](articles/2026-12-hy4-a49b.md)
- [HY4-A49B on H20](deploy-hy4-h20.md)
- [DeepSeek-V4.1-Flash on SM120](deploy-deepseek-v4.1-flash-sm120.md)
- [Support matrix](support-matrix.md)
- [Batch API guide](batch-api-guide.md)
- [Server flags](server-flags.md)
