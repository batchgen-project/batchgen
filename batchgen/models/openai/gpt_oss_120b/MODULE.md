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
whole-model graph capture and worker integration are outside this interface.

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
metadata addresses; the 128 MiB scratch workspace is shared by sequential calls
on the device compute stream. Empty rows use a safe page and are masked to zero.
