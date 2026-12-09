# Deploy HY4-A49B (`tencent/Hy4`) on 4 H20 Nodes

`tencent/Hy4` (`hy_v4_vl`) is a 78-layer sparse MoE model (1 dense layer + 77 MoE layers, 256 routed experts top-8 + 1 shared expert per MoE layer) combining Multi-head Latent Attention (MLA), a DeepSeek Sparse Attention (DSA) indexer (`index_topk=2048`, 21 full + 57 shared indexers across the 78 layers), 4-channel iterative Hyper-Connections (iHC), and BF16 text weights (~1.43 TiB total).

On 4×8 H20 (32 GPUs), BatchGen serves `tencent/Hy4` with **multi-node distributed host-weight storage** (`~395 GiB/node` local shard, `1,024 GiB/node` = `4.0 TiB` cluster-wide Host KV cache, zero runtime cross-node weight transfers under `resident_ep`), unified **DP=4 × TP=8 attention × EP=32 resident MoE** across both prefill and decode, a dual-region paged KV cache (78L MLA latent + 21L page-split FP8 index keys), in-wave & cross-wave prefix caching (`--enable-prefix-cache`), and pre-readiness whole-model decode CUDA graphs.

## 1. Prerequisites

- **Hardware**: 4 nodes × 8× H20 (96 GiB HBM each), RDMA / InfiniBand fabric between nodes, and host RAM sized for the distributed weight shard (`~395 GiB/node`) plus `--host-kv-cache-size 1024` (`1,024 GiB/node` = `4.0 TiB` total Host KV across 4 nodes).
- **Build**: Hopper (`sm90a`) build of `batchgen_kernels` with FlashAttention-3, FlashMLA, and DeepGEMM installed (`./scripts/install_deps.sh --all`).
- **Model ID & distributed store**: pass `--model tencent/Hy4`, `--cache-dir /shared/models/Hy4`, `--converted-ckpt-dir /shared/models/Hy4-converted`, and `--distributed-weight-config /var/tmp/hy4_dist_store/node${RANK}/node${RANK}.json`.

## 2. Architecture & Serving Highlights

- **Multi-node distributed host-weight storage**: Shards the ~1.43 TiB BF16 checkpoint across the 4 nodes (`~395 GiB/node` local compact store holding each node's 64 local routed experts plus replicated dense/attention weights over `hierarchical_gdr`) instead of replicating the full checkpoint on every node, freeing `>1.0 TiB/node` for Host KV (`1,024 GiB/node`, `741,884` 64-token pages cluster-wide). Each GPU loads its 8 local routed experts once at startup into GPU-resident `ResidentEPMoELayer` shards (`resident_ep` for both prefill and decode), so runtime cross-node weight transfers during compute are structurally zero.
- **Unified DP=4 × TP=8 × EP=32**: each node holds one TP=8 attention replica (4 DP groups across 4 nodes) and 1/4 of the routed MoE experts (`64` experts/node; `8` experts/GPU = 1/32 per GPU). Keeping identical parallelism between prefill and decode avoids cross-node KV/weight resharding.
- **Dual-region paged KV cache**: all 78 layers store BF16 MLA latent KV (`576` dims/token = `1,152` bytes/token/layer) and the 21 full-indexer layers store DeepGEMM page-split FP8 index keys (`128` FP8 values + `1` FP32 scale = `132` bytes/token/layer, shared by the 57 shared-indexer layers), totaling `92,628` bytes/token (`5,928,192` bytes per 64-token page). Both device KV (`24.103 GiB/rank`, `4,365` pages/DP group) and host KV (`1,024 GiB/node`, `185,471` pages/node) split their pools automatically.
- **Automatic dense/sparse switch**: sequences with `<= 2,048` tokens use dense MLA; sequences exceeding `index_topk = 2,048` automatically select top-2048 pages through the FP8 paged indexer in both prefill and captured decode CUDA graphs.
- **Whole-model decode CUDA graphs**: dense and sparse graphs across buckets `(1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128)` are captured prior to readiness (`~13 s`) with single-stream `PyNccl` 1-hop DP4 P2P, symmetric-memory NVLink TP8 collectives, fused tiled iHC, split-K router, dual-tile TMA MoE, and shared-expert side-stream RDMA overlap. `NCCL_GRAPH_REGISTER=0` is enabled by default in worker initialization to prevent multi-node IB/VMM registration deadlocks.

## 3. Start the Server (4 × 8 H20)

Run on each node with `RANK=0, 1, 2, 3` and `MASTER_IP` set to node 0's fabric IP (start workers `1..3`, then master `0`):

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_IB_GID_INDEX=3 UCX_IB_GID_INDEX=3

python -m batchgen.launch_http_server \
    --model tencent/Hy4 \
    --cache-dir /shared/models/Hy4 \
    --converted-ckpt-dir /shared/models/Hy4-converted \
    --distributed-weight-config /var/tmp/hy4_dist_store/node${RANK}/node${RANK}.json \
    --listen-port 10900 \
    --world-size 32 --nnodes 4 --node-rank ${RANK} \
    --dist-init-addr ${MASTER_IP}:12355 \
    --prefill-attention-tp 8 \
    --prefill-moe-mode resident_ep \
    --decode-attention-tp 8 \
    --host-kv-cache-size 1024 \
    --gpu-memory-frac 0.90 \
    --enable-prefix-cache \
    --fast-init \
    --max-model-len 73728 \
    --storage-path /shared/storage/hy4
```

Notes:

- `--distributed-weight-config` is recommended on all 4-node deployments so each node stores only ~395 GiB of weights and can allocate `1,024 GiB/node` (`4.0 TiB` cluster-wide) to `--host-kv-cache-size`.
- `--enable-prefix-cache` enables the dual-region (MLA latent + page-split FP8 DSA indexer) in-wave prefix pool, prefix-aware `packing_v2` DP-group placement, Host-KV deduplication, and GPU decode page sharing.
- `--decode-eplb-mode {off,fixed}` (optional, default `off`) enables opt-in static decode expert-load balancing via `--decode-eplb-map`; leave at `off` for default 4×8 H20 BF16 serving.
- `--max-model-len 73728` supports 64K-token prompts plus 4K-token completions (such as `narrativeqa-64k-distinct` and `narrativeqa-64k-grouped`); pass `--max-model-len 32768` or `-1` if your workload uses shorter contexts.
- `--gpu-memory-frac 0.90` yields `24.103 GiB/rank` of device KV cache (`4,365` 64-token pages per DP group = `1,117,440` aggregate GPU KV tokens across 4 DP groups) while retaining headroom (`16 GiB` prefill workspace) for whole-model CUDA graphs and 131K-token packed prefill micro-batches.
- Verify readiness via `curl -s http://127.0.0.1:10900/health` (`{"status":"healthy"}`).

## 4. Submit Jobs

Submit OpenAI-compatible Batch API jobs targeting `"model": "tencent/Hy4"` per the [Batch API Guide](batch-api-guide.md). The vendored checkpoint Jinja template honours `enable_thinking` (thinking traces are delimited by `<think:opensource>...</think:opensource>`). For standardized multi-dataset performance reproduction, see [`benchmarks/README.md`](../benchmarks/README.md) and the [HY4-A49B release article](articles/2026-12-hy4-a49b.md).
