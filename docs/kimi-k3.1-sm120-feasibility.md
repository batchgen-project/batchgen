# Kimi-K3.1-Pro on RTX PRO 5000 (SM120)

**Eight nodes with eight GPUs each** are the smallest of the layouts below that
can hold the resident K3 decode weights and a full group of user slots under
both memory budgets. This is a sizing result. BatchGen does not yet support
`moonshotai/Kimi-K3.1-Pro` (`kimi_k31`) on this hardware. For a supported
deployment, see the [H20 guide](deploy-kimi-k3.1-h20.md).

## 1. Model and hardware

The target is the 72 GiB PCIe RTX PRO 5000. The
[device signature](../batchgen/hardware/machine_family.py) for
`MachineFamily.PRO5000` matches compute capability 12.0, 110 SMs, a CUDA
total of 70,000–78,000 MiB inclusive and an x86 host (`x86_64` or `AMD64`).
The profile assumes eight GPUs per node. The matcher does not check the bus
or require exactly 72 GiB.

[K3_GEOMETRY](../batchgen/models/moonshotai/kimi_linear/machine_profile.py)
uses 93 layers (one dense, then 92 MoE), hidden size 7,168 and 896 routed
experts per MoE layer. Each MXFP4 expert takes 17,547,264 bytes including
scales. With attention tensor parallelism (TP) fixed at eight GPUs per node:

- **24 MLA layers** replicate a BF16 latent of width 576 (`kv_lora_rank` 512
  plus 64 rotary dimensions) on each rank, or 27,648 bytes per token per rank
  across all layers.
- **69 KDA layers** keep 53.57 MiB of convolution and recurrent state per
  sequence per rank.
- **K3.1** adds a sparse-attention (DSA) index key on each MLA layer. The
  [FP8 key and scale](deploy-kimi-k3.1-h20.md) add 132 bytes per token per
  layer, or 12.375 MiB per rank at 4,096 tokens. The K3 solver below counts
  only the MLA latent and KDA state, so its slot counts are upper bounds.

## 2. Decode memory per GPU

Expert parallelism (EP) spans all GPUs. Each rank holds
`92 × (896 / EP) × 17,547,264` bytes of routed weights. To estimate the
remaining decode base, subtract each profile's own resident shard from its
measurement-based `decode_budget.non_slot_base_gib`. With latent projections
and vocabulary sharded, this gives 22.41 GiB on `_H200_W16` and 25.46 GiB on
`_B300_W8`. Neither value was measured on SM120.

Projected decode memory per rank before graphs, slots and KV, using both
reference bases. Totals use unrounded inputs.

| Nodes × GPUs | EP | Experts per rank per layer | Shard (GiB) | Shard + base (GiB) | K3 result |
|---|---:|---:|---:|---:|---|
| 1 × 8 | 8 | 112 | 168.39 | 190.79–193.85 | Infeasible |
| 2 × 8 | 16 | 56 | 84.19 | 106.60–109.65 | Infeasible |
| 4 × 8 | 32 | 28 | 42.10 | 64.50–67.56 | Infeasible |
| 8 × 8 | 64 | 14 | 21.05 | 43.45–46.51 | Hardware floor |

For a 72.0 GiB device, `K3DecodeBudget` allows 61.2 GiB at 0.85 utilization
or 68.4 GiB at 0.95. Reserve 2.0 GiB for CUDA graphs and 17 non-user KDA
slots (0.89 GiB) as in the B300 calculation. At 4 × 8 the base alone exceeds
61.2 GiB. At 0.95, after graphs, the lower base leaves just under 1.90 GiB
and the higher base already exceeds the budget. Even the lower base funds
only 6.39 user slots after the non-user reserve, short of one TP8 group.

Projected 8 × 8 capacity at 4,096 tokens per sequence. Free memory is per
rank after both reserves. Each row runs `solve_kda_user_slots` with
`extra_physical_slots=17` and rounds down to a multiple of eight per node.

| Utilization | Budget (GiB) | Free for user state and KV (GiB) | K3 user slots per node |
|---:|---:|---:|---:|
| 0.85 | 61.2 | 11.8–14.9 | 72–88 |
| 0.95 | 68.4 | 19.0–22.1 | 120–136 |

The lower capacity uses the B300 base. Each K3 sequence costs 53.57 MiB of
state plus 108 MiB of MLA KV per rank. Prefill and K3.1 indexer memory need
separate validation before setting an admission limit.

## 3. Host memory per node

The [K3 H200 guide](deploy-kimi-k3-h200.md) quotes about 1,454 GiB for a
full replicated store. Only routed experts are divided among nodes. The
[compact store builder](../batchgen/models/moonshotai/kimi_linear/store_builder.py)
keeps a page-aligned copy of the other tensors on every node.

At eight nodes each node owns 112 experts per layer, or 168.39 GiB of routed
weights across 92 layers. The exact per-node size in bytes is
`store_bytes = replicated_bytes + 92 × 112 × module_bytes`. Assuming the
same packing as the full store, subtracting 1,347.12 GiB of routed weights
from the approximate total leaves about 107 GiB replicated, or **about
275 GiB per node**. Use the generated K3.1 store's `store_bytes` for the
actual allocation, with additional host memory for KV and runtime buffers.

## 4. What must change before launch

1. **Support eight-node stores.** Extend `DISTRIBUTED_NODE_COUNTS` from
   `(2, 4)` to `(2, 4, 8)` in the [Python validator](../batchgen/models/moonshotai/kimi_linear/distributed_weight_store.py)
   and update both the [weight loader](../core/Weights_Storage/Weights_Storage.cpp)
   and the [distributed daemon](../core/Weights_Storage/distributed_weight_daemon.cpp)
   to accept and validate eight owners.
2. **Run native SM120 kernels.** Integrate and verify MXFP8 × MXFP4 grouped
   GEMM with K3's SiTU activation for MoE. A SwiGLU-only fused `fc1` cannot
   substitute for it. [FlashInfer v0.7.1's SM12x implementation](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.1/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_mxfp8_mxfp4_fc1_act.py#L80)
   lists both activations. K3.1 also needs an open-source SM120 DSA indexer
   scorer and key writer integrated with the runtime preflight.
3. **Qualify a live 8 × 8 cluster.** Verify store loading, prefill, graph
   capture, decode memory including index keys, and output accuracy on all
   64 GPUs before registering `(MachineFamily.PRO5000, 64)` in `K3_PROFILES`.
   Today `k3_engine_profile(MachineFamily.PRO5000, w)` raises
   `UnsupportedK3TopologyError` for every world size.
