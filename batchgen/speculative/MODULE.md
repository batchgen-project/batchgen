# Speculative decode runtime

This package supplies CPU policy decisions, tensor chain acceptance and injected
decode-step adapters. Runtime entrypoints construct executors through the process
composition root. No worker, scheduler or server implementations are imported.
The registered algorithms are eager PyTorch implementations. They do not enable
a serving decode loop, GPU KV writer, CUDA graph or pinned readback backend.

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


## Algorithm providers

The composition root exposes `create_spec_algorithm(name, cfg=...)` for `eagle3`,
`dflash`, `mtp`, `dfly` and `dspark`. Registry discovery remains independent of PyTorch;
providers import lazily when constructed. Unknown names fail immediately. Pass
an already loaded algorithm to `create_decode_step_executor`. Each algorithm
honors the selected depth, including zero and empty batches. CPU tests use small
hidden dimensions with the complete proposal widths; they do not establish
released-checkpoint parity or serving performance.

`load(engine, draft_path, cfg)` requires an explicit frozen algorithm config
at construction or load. A mapping can contain config fields and `state_dict`.
External heads require exactly one state dict or checkpoint path; directories
resolve `model.safetensors`, and tensor-only PyTorch checkpoints are supported.
Keys, tensor shapes and dtypes must match exactly. There is no random-weight
fallback. Native providers may obtain `mtp_state_dict` or `dfly_state_dict` from
the engine. They also accept the corresponding native checkpoint prefixes.
Supply only the drafter's state, not an entire target checkpoint.

Checkpoint-owned head constructors preserve their declared parameter shapes
under the server's host-weight placeholder policy. The construction scope is
context-local and restores on failure; borrowed target modules remain shared.
Strict loading reports both actual and expected shape/dtype on a mismatch.

Engine handles declare `model_name`, `has_linear_attention_state`, `device` and
`dtype` (BF16 or FP32). They expose callable `target_embed_tokens(ids)` and
`target_lm_head(hidden)`. The head must return the complete global vocabulary;
the callable owns any TP communication. Algorithms never inspect target weight
storage. HY4's callable must preserve FP32-output projection. HY4 also exposes
`greedy_lm_head(hidden)` through the target interface, injected into DFly as
`target_greedy_lm_head`. It returns global int64 token IDs without gathering full
logits. Shards exclude vocabulary padding and resolve equal maxima to the lowest
global token ID; the local projection retains exactly the full-logit arithmetic.
Stochastic proposals continue to use full logits and probabilities. Reference
engines without the greedy callable retain the full-logit API with a load-time
warning. Confidence remains the independent learned confidence-head output.

DFly heads retain query offsets and each layer's local causal mask as
nonpersistent buffers. They move with the head, are included in resident memory
accounting, and add no checkpoint keys. The model-owned target KV provider lends
one sparse context per layer/index pair for the duration of a proposal; callers
must consume it before requesting the next proposal. HY4 CUDA target verification
uses its prewarmed decode transformer graph, and the adapter restores flat graph
outputs to `[B, K+1, ...]`. Provisional Host KV snapshots remain owned by
`AcceptedKVOffload` until retirement, independent of graph buffer reuse.
The model-side graph lifecycle and KV contracts are documented in
[`docs/hy4-speculative-verification.md`](../../docs/hy4-speculative-verification.md).

Adapter prefix snapshots and write widths keep tensor version counters under
inference mode, enabling layer-shared KV metadata. Step-bound assertions stage
host limits through one pinned, asynchronous copy and retain first-invalid-row
error precedence. Hidden tap selection and zero-count preservation run once per
layer across the batch; only Python row ownership is updated per sequence.

Recurrent target state is rejected at load and executor construction until the capability
explicitly supports checkpoint/rollback.

- EAGLE-3 fuses its ordered target taps, concatenates normalized embeddings and
  features for a single decoder's Q/K/V projections, and autoregresses. Optional
  hot-vocabulary logits scatter through absolute `d2t` token IDs before FP32
  normalization; `t2d` must be its exact inverse, with -1 outside the hot set.
  RoPE supports explicit linear and Llama-3 frequency scaling. Frequency math
  stays FP32 even when the drafter weights and activations are BF16, using the
  released reciprocal-of-positive-power construction. RMSNorm rounds normalized
  values back to the activation dtype before applying its learned scale.
  Nested EAGLE architecture flags are validated: this provider implements one
  decoder with auxiliary fusion, separate embedding/hidden input norms and a
  final norm, without an MTP norm. Other declared layouts fail at startup.
- DFlash caches each target tap's projected conditioning K/V. One non-causal
  forward processes the full configured block, even for a shorter selected
  draft depth. `sample_from_anchor` selects output positions starting at zero
  or one. Query-block K/V never become durable conditioning.
  Qwen3 checkpoints retain per-head Q/K norms and all declared attention biases,
  including the output projection. YaRN honors unrounded correction ranges when
  `truncate=false`. Both external providers borrow the target embedding and
  global-vocabulary projection without copying weights; position and vocabulary
  shape mismatches are errors.

- Native MTP applies `enorm(embed) || hnorm(previous_hidden)`, `eh_proj`, an
  injected `engine.mtp_decoder`, and `shared_head.norm` before target projection.
  The decoder remains a shared module: no dense substitute for native MLA/MoE
  is constructed. Its signature is `(hidden, positions, *, context, metadata)`
  returning `(hidden, k, v)`. Metadata carries the view, `mtp_layer_idx` and
  `index_share_for_mtp_iteration`. When private KV is enabled, K/V must use the
  configured `[B,T,num_key_value_heads,head_dim]` representation. A model adapter
  owns any translation of native compressed storage and index-sharing metadata.
- HY4 DFly retains the fixed fusion/correction/confidence/final-norm keys and
  every per-layer MLA key from the model weight map. It performs one block
  forward followed by sequential hidden correction using the preceding sampled
  token. Fusion uses the learned gate directly. Confidence is diagnostic device
  state; it does not truncate the selected proposal. DFly reads target latent
  KV through `engine.target_kv_provider(view, *, kv_layer, index_layer,
  query_positions) -> DflyTargetKV`. The provider returns normalized latent KV,
  rotated keys and the exact per-query context mask after target sparse index
  selection. Query KV is ephemeral, so DFly declares no private draft KV.
  With `dfly_enable_ihc`, target taps are `[B,T,hc_mult,H]` (or `[B,hc_mult,H]`
  for one position). `engine.target_hidden_reduce` applies the target's learned
  carrier reduction; missing reducers fail loudly. This flag enables carrier
  input handling, not iHC inside the released dense draft blocks.
  DFly norms follow HY's native order: normalize and apply the learned scale
  in FP32, then return the input activation dtype. Checkpoint norm parameters
  retain their declared dtype; FP32 scales must not promote the residual stream
  or break the BF16 target-KV and projection contracts.

Released GPT-OSS checkpoint contracts are covered by the exact config and BF16
tensor inventories in `tests/speculative/fixtures/`. Full-size sparse safetensors
are parsed by the real reader, then exercised with FakeTensor CPU execution;
separate CPU numerical tests cover norm/RoPE math and target attention seams.
These checks establish schema and execution contracts, not trained-weight
generation quality or GPU kernel parity.

## Prefill history and verification

`SpecCapability.prefill_history_mode` determines what `ServingSpecRuntime.bind_rows`
restores for new or resumed rows. All modes keep input IDs in the host store
for prefix matching.

- `anchor_only` (DFly) keeps the latest committed tap and selection per layer.
  Full history restore is unavailable. Algorithms with draft KV cannot use this
  mode because resume must rebuild that KV.
- `hidden_history` (DFlash and DFlash2) retains hidden and selection history.
  Restore skips the padded input ID tensor.
- `hidden_and_token_history` (default, EAGLE-3 and native MTP) also restores
  `input_ids` for draft prefill.

`SpecHiddenTapStore.configure_retention` accepts repeated settings but rejects
changes once entries, prefix snapshots or a staging reservation exist.
`reserve_staging` fixes the geometry and capture spec. `stage` leases one of
two slots and fails if both are busy. After copy completion, `retire` validates
the lease, copies committed data into owned storage and returns the slot.

For sparse layers, `ServingVerifyContexts.bind_rows` requires captured selections
when the context exceeds `index_topk`. For shorter or equal lengths with no
selection, it synthesizes only the committed row and, if replay is enabled,
stores `_CausalSelectionHistory(length, topk_width)`. During prefill replay,
`selected` calls `slice(first, width)` with `first = max(0, prefill_start - 1)`
and pads missing rows with `-1`. Replay requires retained selection history.

The worker registers runtime captures as `spec_runtime.verify` and requested
manager graphs as `parallel_manager.verify` through `CapturedGraphOwner.verify`.
Both follow the [worker graph lifetime](../worker/MODULE.md#decode-graph-lifetime)
and must survive suspension until release.

## Draft state and alignment

Prefill/resume supplies device context lengths in `view.state.cache_seqlens`.
With `anchor_only_taps=True`, `AlgorithmBase._prime` takes one tap per nonempty
batch row and uses `history_width` for the logical context width. Providers that
replay history receive right-padded host taps separately.
The target's first sampled output is the next proposal's
anchor, provided through `last_tokens`; it is not pre-committed to draft KV.
The caller supplies identical row epochs to prefill, proposal and commit.

An autoregressive cache entry pairs target feature h[t-1] with token[t]'s
embedding, so prompt prefill creates T-1 entries. After verify accepts n outputs
(including the replacement/bonus), commit discards all speculative entries and
replays the anchor plus n-1 accepted drafts with verified target features. It
adds n entries; the new bonus remains the next anchor. This also handles K=0.
The next proposal uses the final accepted target tap, never a rejected suffix.
DFlash instead appends the n verified target conditioning entries. Neither
algorithm mutates the adapter's shared cache lengths or token state.

`DraftKVCacheStore(max_tokens=...)` fixes the maximum per-sequence capacity. Its
`rollback(ids, accepted_counts)` argument is an **absolute new logical length**,
not an increment or the adapter's acceptance count. Lengths stay on device;
`slice_active` returns padded K/V plus device lengths and a mask. Stats expose
allocation sizes from tensor metadata and logical lengths as tensors. Overflow
fails; no capacity growth or host length mirror is hidden in the hot path.
At retired allocator boundaries, `prepare_rows` can enlarge admitted buffers
within the joint token budget while retaining committed KV and device cursors.
Row reorder and page growth retain surviving draft state. Only newly admitted
or resumed rows restore host history and rerun draft prefill. Native MTP selects
that prefill cohort's page-table rows, then restores the full decode cohort;
empty peers participate in the globally agreed prefill collective schedule.
MLA rings retain their absolute cursors and fixed storage across boundaries.
GQA stores admitted rows in one packed token slab per layer, with device row
offsets, capacities and lengths. MLA stores fixed rings in contiguous slabs.
Append scatters only the supplied block through unique batched indices; it never
gathers a whole context for a one-token write. Rollback updates only device
cursors across all layers, with work independent of context capacity and KV
width. Raw storage beyond a logical length may contain stale values, including
non-finite values. Batched slices mask invalid storage to zero before attention;
subsequent writes overwrite from the cursor. Retired-boundary GQA repacking may
move buffers while preserving committed contents and lengths. Persistent slabs
and cached indices are allocated outside inference mode so no-grad calls may
mutate them safely. Host sequence IDs only select cached device row indices;
no device length is read back to construct a shape or select a Python branch.

Greedy sampling selects tokens without constructing discarded probabilities.
EAGLE-3 reduces its draft vocabulary directly to target IDs, preserving global
argmax tie order even for an unsorted vocabulary map. Stochastic proposals retain
the full scattered logits and proposal-distribution contract.
CUDA GQA processes the batch with one SDPA call at native query
precision. CPU reference computation uses FP32 for BF16 inputs and tiles
queries and KV groups when the score or KV element budget requires it.
A batch that cannot fit one query for one group is rejected before conversion.
Causal, sliding-window and per-row prefix masks are
combined before SDPA; a fully masked query returns finite zeros. Non-causal
block attention allows future keys within the block while applying the same
window lower bound. Commit gathers each captured layer's accepted hidden states
in one batch and validates count bounds.
CPU regressions check numerical results and operation counts; GPU latency and
released-checkpoint quality require separate hardware validation.

Finish and eviction drop private state. Resume rebuilds it from the complete
restored context. Private draft KV has no host mirror: it is disposable derived
state, and reconstruction is mandatory before reuse. Target KV remains owned
by the injected backend. Native decoder binding, HY4 sparse-context selection
and learned carrier reduction must be supplied by model integration; these
algorithm modules do not modify model loading or worker execution.


## DFlash2 MLA checkpoint

`DFlash2DraftModel` dispatches independently of the GQA `DFlashDraftModel`.
The released Kimi draft reads an ordered `CaptureSpec` containing layer IDs,
`attn_res`, hidden width and checkpoint provenance. Kimi computes each tap with
the next decoder layer's attention depth mixer without appending to or resetting
the residual bank. The same helper serves prefill, verify and whole-model graph
bodies. Host history, prefix snapshots and staged retirement retain that identity;
a mismatched stream, order, width or provenance fails before reuse.

The five-layer draft uses normalized latent MLA KV, interleaved RoPE and
DeepSeek YaRN amplitude and softmax scaling. A causal 1024-token attention window
uses absolute positions. Each ring retains an additional verification block for
rollback; rollback beyond a complete retained window is rejected. Serving reserves
all rings before target-pool sizing and charges their measured fixed bytes once,
including absolute-length metadata. Target pages have zero marginal draft cost.
Eviction releases a row lease; resume rebuilds the ring from host target history.

MLA attention consumes a batched compressed cache slice directly. Absorbed MLA
projects queries into latent space and never expands the full cached KV into
attention heads. Geometry-derived batch/head/query tiles bound FP32 workspaces
and score/probability storage; compressed inputs keep their released dtype.
The FP32 value reduction and output projection round once at the activation
boundary. Rollback retains the ring floor and changes only absolute ends; a
request outside the complete retained window fails before updating any cursor.
DFly reads its injected target MLA context and owns no private draft KV ring.
Ring append scatters at most the supplied block width or ring capacity, using
unique slots and preserving masked lanes. Overlong valid prefixes retain their
last ring-sized suffix; padding beyond each row's valid count is never appended.

The explicit TP1/TP8 draft layout replicates low-rank down projections, latent KV,
context fusion, norms, convolutions and selector tables. Attention up projections
split heads, MLP gate/up split intermediate rows, and output/down projections
split input columns followed by sum reductions. Target embedding and LM-head
callables retain their own vocabulary collectives. Checkpoint loading validates
all full tensor names, shapes and dtypes before copying rank-local slices.

Each dynamic grouped convolution wraps both input and output of its sublayer.
The candidate selector takes the target head's global top-32 logits and conditions
each proposal on the preceding selected token. It returns the realized conditional
proposal distribution, including point masses for greedy rows, to rejection
sampling. Only accepted target features become conditioning KV. Draft depth zero
still verifies and commits the anchor through the same target transaction.

## DSpark

The eager CPU provider borrows global embedding and logit callables and binds
the target's `mtp_state_dict` (three `mtp.*` stages). It concatenates pre-layer
HC means in capture order. Prefill and resume seed a 128-position latent ring
from the last window of target history. All five draft slots attend to one
another and the ring, even when policy requests a shorter proposal. They never
enter persistent state. Verification projects a separate K+1 buffer. Only the
prefix selected by the final counts, including the anchor input, replaces ring
slots. Eviction drops the sequence's ring.
