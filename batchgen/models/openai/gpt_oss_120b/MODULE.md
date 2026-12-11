# GPT-OSS-120B speculative target interface

This module owns GPT-OSS model execution and its CUDA graph adapter. It uses
shared attention, MoE, and paged-KV kernels; callers own scheduling, KV page
allocation, acceptance, and host-state commits.

## Residual capture

`GptOssModel.forward` and `GptOss.forward` accept
`capture_layer_indices: tuple[int, ...] = ()`. Indices are zero-based decoder
layer IDs. Each tap is the residual after that layer's attention and MoE,
before the next layer's normalization (and before the final normalization).
Invalid types, duplicates, and out-of-range indices fail before execution.

The released NVIDIA EAGLE-3 IDs `(1, 17, 32)` already use this convention:
[ModelOpt 0.35.0](https://github.com/NVIDIA/Model-Optimizer/blob/0.35.0/modelopt/torch/speculative/plugins/transformers.py)
registers forward hooks on those decoder layers. The released DFlash IDs
`(1, 9, 17, 25, 33)` also name decoder outputs:
[its feature extractor](https://huggingface.co/z-lab/gpt-oss-120b-DFlash/blob/1278df34f0a7bd2c8588a27f49048aaa05c7db00/utils.py)
selects HF `hidden_states[layer_id + 1]`, since HF index zero is the embedding.
Neither checkpoint's IDs should be decremented before capture.

An empty tuple preserves the existing return type and tuple length. With taps,
`GptOssModel` appends a `dict[int, Tensor]` to its output tuple. `GptOss` exposes
that dictionary as `captured_hidden_states` in its dictionary-style output or
as the last tuple element. Each tensor owns a snapshot with shape `[B, S, H]`.

`WholeModelSegment` and `GptOssCudaGraphAdapter` accept the same capture tuple
at construction, before graph capture. Output names are
`capture_layer_{idx:03d}_hidden`; BF16 buffers have shape `[bucket, 1, H]`.
The inline layer loop copies residuals to persistent buffers before final norm.
Direct segment outputs are views overwritten by the next execution. Copy them
if their lifetime must extend across replays. Existing graph inputs and logits
remain unchanged; whole-model graphs still execute one token per sequence.

## Verification

`GptOss.get_spec_target_interface()` returns a dictionary containing callable
`embed_tokens`, `lm_head`, and `verify_forward`, model dimensions `hidden_size`,
`num_layers`, `vocab_size`, and `has_linear_attention_state=False`.
The strategy manager binds the full BF16 embedding and output-head skeleton
tensors on each rank. Expert parallelism does not shard this vocabulary, so
the borrowed head produces all 201088 logits without a vocabulary collective.

`verify_forward(input_ids, *, capture_layer_indices=(), position_ids=None)`
accepts `[B, K+1]` and returns `(logits, captured_hidden_states)`, with FP32 logits
`[B, K+1, vocab_size]` and BF16 residuals `[B, K+1, hidden_size]`. An empty capture
tuple returns an empty dictionary. `K=0` is supported.

The caller must bind decode phase state with resident attention weights,
preallocated paged KV, and `cache_seqlens` containing prefix length **plus all
K+1 candidates**. Paged decode derives positions from these lengths. All
candidate K/V are written in one call to the existing per-token paged-KV
kernel. For multi-token queries, `gqa_extend_fa` provides causal suffix
attention, window `(127, 0)` on even layers and full attention on odd layers,
and the existing FP32 LSE-based sink correction. Single-token attention keeps
its decode backend. The same projection and KV-write path serves both shapes.
MoE routing uses `B * (K+1)` tokens; distributed callers must provision that
per-rank token capacity consistently before execution.

Verification does not advance sequence lengths or append candidate KV to host
memory. Acceptance, rollback, and accepted host-KV append belong to the caller.
The GPU pages must be writable for the candidate suffix. Verification runs
through the eager layer path because existing per-layer graphs capture a
single-token attention shape and a committed host-append contract. Multi-token
whole-model graph capture is outside this interface. Serving uses the eager
verify path even when single-token decode graphs are enabled.

Verify RoPE lookup capacity comes from the scheduler's launch context bound,
which includes unretired accepted blocks. Legacy phase metadata contains only
retired CPU counts and cannot bound device positions. Both fused and ordinary
QKV projection gather cached RoPE rows before dtype conversion, avoiding a
full-prefix conversion at each layer. Insufficient rotary-cache capacity fails
explicitly rather than shortening the lookup table.

## Blackwell attention plans

The model entry prepares FlashInfer GQA plans from CPU sequence lengths and
allocator page IDs before its layer loop. Packed and pooled prefill preserve
host cumulative lengths; decode publishes a host length tuple; speculative
verify uses the reserved CPU context bounds and refreshes exact lengths on the
device. Layers share one plan per sliding window and only call `run()`.

CUDA graph owners retain one plan per window and bucket, prepared before
capture. With one query per row and split KV disabled, the schedule covers the
fixed page-table capacity. Capture/replay refreshes device CSR metadata once
before attention, without CPU reads or replanning. Each bucket retains its own
metadata addresses. Each plan owns its 128 MiB float workspace; FlashInfer's
wrapper owns its separate device-integer and pinned-integer planning buffers.
Windows and graph buckets never alias these buffers. Single-query decode and
verify plans use a fixed capacity schedule and refresh exact device metadata
without replanning. Empty rows use a safe page and are masked to zero.

Paged FA2 requires FlashInfer 0.7.1 or later, including its matching kernel
packages. This is the first stable release with upstream #5176: graph plans
must mask padded thread blocks even when split KV is disabled. Earlier
releases can read stale request indices from reused planning workspaces when
a local batch changes. Package requirements, server preflight, and direct
paged-plan creation enforce the same minimum; no alternate attention path is
selected for unequal batches. The query validity mask cannot replace the
kernel's thread-block mask, which must be checked before any metadata read.


## Decode capacity and graph backends

The composition root passes the configured draft depth to the strategy manager
before model construction. The planner's exact token capacity is
`padding_bsz * (max_draft_k + 1)`. Decode MoE allocates that capacity once before
KV sizing, then binds host-agreed token-count views without reallocating storage.
Counts passed at phase entry denote single-token rows; serving verify passes
flattened token counts. A count beyond the configured capacity is an error.
The startup probe exercises the configured verify width with CPU-owned planning
metadata and restores the preceding count, attention plans and graph bindings.

Hopper graph segments use grouped WGMMA. Blackwell segments use the prepared
BF16 expert tensors and the same routing/grouped computation as eager verify;
they allocate no WGMMA descriptors. Expert histograms have fixed output size,
and nonlocal unwritten rows are masked before weighted reduction. All EP
collectives enqueue on the current compute stream. Captured page tables are
gathered into query order before replay, and the KV writer receives matching
row indices. Missing slots and failed replay are errors.
Legacy environment switches that print device tensor values are rejected at
model construction; they are never read from decode or verify forwards.

Membership changes use the count agreement published by the coordinated worker
boundary. A local retirement must never introduce a rank-count collective in
the forward path. Eager and graph steps retain the agreed maximum when one
rank shrinks or becomes empty; rank masks remain on device without scalar
conversion. The model's collectives still execute on every participating rank.

The serving policy caps checkpoint capability at the requested draft depth.
Draft headroom is a future allocation, separate from resident draft storage,
and is deducted explicitly when the worker sizes the target KV pool. Model
EP buffers are already resident in that measurement. Eager and graph transient
memory still use the worker's existing memory-fraction reserve; the startup
probe reports their measured peak separately. Each retained attention plan
adds 128 MiB plus FlashInfer-owned planning storage. Graph plans remain live
in the post-capture residency measurement; unchanged eager plans reuse their
allocations and replaced plans are released with their wrappers.
