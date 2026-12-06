# Deploy HY4-A49B (`tencent/Hy4`) on 4 H20 Nodes

`tencent/Hy4` (`hy_v4_vl`) is a 78-layer sparse MoE model (1 dense layer + 77 MoE layers, 256 routed experts top-8 + 1 shared expert per MoE layer) combining Multi-head Latent Attention (MLA), a DeepSeek Sparse Attention (DSA) indexer (`index_topk=2048`, 21 full + 57 shared indexers across the 78 layers), 4-channel iterative Hyper-Connections (iHC), and BF16 weights (~1.43 TiB text weights).

On 4×8 H20 (32 GPUs), BatchGen serves `tencent/Hy4` with unified **DP=4 × TP=8 attention × EP=32 resident MoE** across both prefill and decode (no prefill-to-decode parallelism reshard), a dual-region paged KV cache (MLA latent + page-split FP8 index keys), host-side KV offloading, and pre-readiness whole-model decode CUDA graphs.

## 1. Prerequisites

- **Hardware**: 4 nodes × 8× H20 (96 GiB HBM each), RDMA / InfiniBand fabric between nodes, and sufficient host RAM per node for the BF16 checkpoint (~1.43 TiB) plus `--host-kv-cache-size` (250 GiB recommended).
- **Build**: Hopper (`sm90a`) build of `batchgen_kernels` with FlashAttention-3, FlashMLA, and DeepGEMM installed (`./scripts/install_deps.sh --all`).
- **Model ID**: pass `--model tencent/Hy4` together with `--cache-dir /shared/models/Hy4` pointing to the downloaded HuggingFace checkpoint (`config.json`, `tokenizer.json`, `chat_template.jinja`, and BF16 safetensors shards).

## 2. Architecture & Serving Highlights

- **Unified DP=4 × TP=8 × EP=32**: each node holds one TP=8 attention replica (4 DP groups across 4 nodes) and 1/32 of the routed MoE experts (`8` experts per GPU). Keeping identical parallelism between prefill and decode avoids cross-node KV/weight resharding.
- **Dual-region paged KV cache**: every layer stores both the BF16 MLA latent KV (`576` dims/token) and the DeepGEMM page-split FP8 index keys (`128` FP8 values + `1` FP32 scale = `132` bytes/token). Both device KV and host KV split their pools automatically.
- **Automatic dense/sparse switch**: sequences with `<= 2,048` tokens use dense MLA; sequences exceeding `index_topk = 2,048` automatically select top-2048 pages through the FP8 paged indexer in both prefill and captured decode CUDA graphs.
- **Whole-model decode CUDA graphs**: dense and sparse graphs across buckets `(1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128)` are captured prior to readiness with dual-regime EP dispatch (`dp4_full` for `bucket <= 48`, `world32` for `bucket >= 64`) and shared-expert side-stream RDMA overlap.

## 3. Start the Server (4 × 8 H20)

Run on each node with `RANK=0, 1, 2, 3` and `MASTER_IP` set to node 0's fabric IP:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_IB_GID_INDEX=3 UCX_IB_GID_INDEX=3

python -m batchgen.launch_http_server \
    --model tencent/Hy4 \
    --cache-dir /shared/models/Hy4 \
    --listen-port 10900 \
    --world-size 32 --nnodes 4 --node-rank ${RANK} \
    --dist-init-addr ${MASTER_IP}:33001 \
    --kv-dtype bf16 \
    --host-kv-cache-size 250 \
    --prefill-attention-tp 8 \
    --prefill-moe-mode resident_ep \
    --decode-attention-tp 8 \
    --enable-prefix-cache \
    --fast-init \
    --max-model-len 73728 \
    --storage-path /shared/storage/hy4
```

Notes:

- `--enable-prefix-cache` enables the dual-region (MLA latent + page-split FP8 DSA indexer) in-wave prefix pool, prefix-aware `packing_v2` DP-group placement, Host-KV deduplication, and GPU decode page sharing.
- `--max-model-len 73728` supports 64K-token prompts plus 4K-token completions (such as `nqa64k-distinct-v1` and `nqa64k-grouped-v1`); pass `--max-model-len 32768` or `-1` if your workload uses shorter contexts.
- `--gpu-memory-frac` defaults to `0.90`, yielding ~21.7 GiB/rank of device KV cache (~3,930 64-token pages per DP group = 1,006,080 aggregate GPU KV tokens across 4 DP groups) while retaining headroom for whole-model CUDA graphs and 131K-token packed prefill micro-batches.
- Verify readiness via `curl -s http://127.0.0.1:10900/health` (`{"status":"healthy"}`).

## 4. Submit Jobs

Submit OpenAI-compatible Batch API jobs targeting `"model": "tencent/Hy4"` per the [Batch API Guide](batch-api-guide.md). The vendored checkpoint Jinja template honours `enable_thinking` (thinking traces are delimited by `<think:opensource>...</think:opensource>`). For standardized multi-dataset performance reproduction, see [`benchmarks/README.md`](../benchmarks/README.md).
