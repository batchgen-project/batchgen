# Speculative decode runtime

This package supplies CPU policy decisions, tensor chain acceptance and injected
decode-step adapters. Runtime entrypoints construct executors through the process
composition root. No worker, scheduler or server implementations are imported.
This stage supplies scaffolding; it does not enable a serving decode loop or ship
a production drafter, GPU KV writer, CUDA graph or pinned readback implementation.

`AdaptiveSpecSchedulingPolicy` makes constant-time decisions from concurrency and
an acceptance EMA. Retirement consumes the contract's B counts in O(B); EMA state
is O(1). Draft acceptance excludes the bonus and already-finished rows. Budget/EOS
truncation is conservatively counted as reduced acceptance because the current
retirement contract does not carry the number of attempted draft positions.

`greedy_chain_accept` and `stochastic_chain_accept` accept [B,K] int64 drafts and
[B,K+1,V] target scores. Rejection sampling uses normalized FP32 probabilities.
Its [B,K+1] uniform input provides K acceptance draws and one independent
categorical draw. The bonus uses the first rejection's positive residual, or the
last target distribution if all drafts match. Outputs are padded with -1 after
the first EOS (inclusive), remaining budget or finished-row mask. Tensor value
validation uses asynchronous device assertions; shape/dtype errors raise on CPU.

Adapters share a single implementation of state advance, event retirement and
compaction. `DecodeTensorState` stores int32 cache lengths and remaining budgets,
int64 last tokens and bool completion masks. A `StepView` captures old tensor
handles so subsequent launches and compaction do not alter pending outcomes.
`StepView.write_widths` implements the tensor equivalent of
`clamped_verify_write_width`, additionally limited by the plan's write cap and
finished-row mask. The injected backend MUST apply `write_mask` to every KV pool;
an adapter cannot undo out-of-bounds writes by an incorrect backend.

Callback signatures:

- Vanilla `forward_fn(view) -> SpecAcceptResult` performs the sole forward and
  sampler for that step.
- Speculative `verify_forward_fn(view, proposal) -> SpecVerifyResult` performs
  the sole target forward at K+1 positions. Every algorithm must honor
  `view.draft_k`, including K=0; there is no worker-side fallback branch.
- `event_factory(accepted, completion_flags) -> StepEvents` runs after commit,
  records a forward event, enqueues a tiny pinned CPU readback and records its
  event. Its `readback_fn()` returns immutable CPU `(counts, flags)` tuples only
  after both event queries succeed. The closure retains its pinned buffers.
- `compact_fn(state, permutation, batch_key=..., row_epochs=...)` gathers tensor
  state on device and returns `DecodeTensorState`. Destination identities must
  be a subset/reordering of existing (id, epoch) pairs and must agree with the
  permutation. New-row initialization is outside this gather-only operation.

The adapter owns shared state advances. Algorithm `on_commit` owns private draft
KV and other private state, and must not mutate the shared input view. The caller
owns algorithm load, prefill, finish, eviction and resume notifications; it must
order them with the same row epochs and events. Retirement is in launch order,
but an old outcome remains valid after live-state compaction. Repeated or forged
outcomes are rejected. Any failure after launching makes the executor unusable.

The offload event ring is independently owned by `DecodeRoundAsyncChannel`.
Its optional task handles require `done()` and `exception(timeout=0)`; native
wait-only tasks need a non-blocking error adapter before they can be registered.
Both pool events and task results must retire before source references are
released. Failed offloads latch an error and prevent row reclamation/reset;
they never advance a successful durability watermark.
