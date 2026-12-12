# Model execution and speculative verification

Model implementations own tensor math, attention metadata, weight binding and
model-specific graph execution. Serving supplies prepared KV managers and
host-agreed token counts; model code must not read device state back to make
per-step routing decisions.

## HY4 verification graph

`HyV4ForCausalLM.verify_forward` accepts sequence-major `[B, W]` input IDs.
CPU reference callers supply per-layer `HyV4VerifyAttentionContext` objects.
CUDA serving supplies `HyV4VerifyGraphContext` with primary/auxiliary managers,
a host context-length bound, a capture callback and the `last_topk` destination.
An unavailable or incompatible serving graph logs its exact reason and raises.
Explicit eager CUDA callers receive a warning.

`HyV4DecodeStepGraph.verify_multi_token` reuses the decode transformer segments.
Row `b * W + t` has position `prefix[b] + t` and readable length
`prefix[b] + t + 1`. Capped rows retain their query position but cannot read
unwritten tails; a zero write width produces zero readable length. Identity
slots select read metadata. Separate write slots use `-1` for each invalid row,
including non-contiguous finished sequences and the padded suffix. Both native
primary and auxiliary KV writers inspect this sentinel before any page access.
Empty attention rows are normalized before sink scaling, so undefined native
outputs cannot contaminate later-layer KV snapshots. Verification warmup also
exercises zero readable lengths; the scorer guards its own scheduling lengths.

The primary and auxiliary page tables are gathered independently from each
manager's prepared slots. CUDA replay returns flat logits/hidden rows;
`TargetVerifyAdapter` restores `[B, W, ...]`. Layer captures retain either the
collapsed hidden representation or all iHC channels, fixed at capture time.

Replay snapshots all layer KV, auxiliary FP8/scales, requested hidden captures
and full-indexer selections before another replay can overwrite static buffers.
`BoundedVerifyWriter.capture_graph` records those snapshots without writing KV
again. `AcceptedKVOffload` retains them until CPU acceptance retirement chooses
the committed prefixes. Dense selections are ascending causal positions with
int32 `-1` padding; sparse selections preserve the native scorer's output.

The manager derives speculative buckets from maximum batch, checkpoint block
width and TP alignment. Capture layers, block width and carrier collapse use
the checkpoint values and native DFly configuration defaults. Vanilla keeps its
existing ladder. Both attention
regimes and the fixed capture signature must be captured before replay.
Deployments that skip startup prewarm lazily capture the complete ladder on the
first verification, with a warning identifying the startup omission and capture
shape. This one-time call can compile kernels, synchronize and allocate; it is
outside steady-state replay. Memory exhaustion fails rather than reducing shape
coverage. Replay uses the existing host-agreed token count, including empty local ranks, and
rejects changed KV pool storage or an unprepared shape/signature.

## DFly target KV ownership

`ServingVerifyContexts.target_kv` gathers the committed sparse selection on
device. Slot casts and gathered page-table rows are shared within one proposal's
query tensor and refreshed on the next query block. Large gathered KV workspaces
are reused per `(KV layer, index layer)` after the previous proposal has consumed
them. Returned contexts are borrowed until the next proposal; durable KV offload
uses the separate snapshots above. `bind_rows` clears all cohort-local caches.

CPU tests interpret native kernels and replay while exercising the real graph
body, projections, indexing, capture and offload contracts. They do not establish
native CUDA numerical parity, capture compatibility or performance.
