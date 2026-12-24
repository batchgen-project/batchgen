# Deployment sequence length

`--max-model-len` sets the deployment's prompt-plus-completion limit, `L`.
The default is the registered model context length. An explicit value must be
between 2 and that context length. `--max-model-len=-1` opts into startup
auto-fit; other values never silently shrink to fit memory.

Before worker readiness, the worker loads decode residency, measures the GPU
pool budget, and checks every rank and every node's host KV regions. The
node-shared input-ID pool must also hold one sequence. GPU regions use the
same equal-page-count budget split as allocation. For a region with `P` tokens
per page, `B` bytes per page across its physical layers, and replication factor
`G`, one sequence requires `ceil(L / P) * G` pages and that count times `B`
bytes. GPU checks run per rank with `G=1`; host checks conservatively reserve
the attention group size on every node. Input IDs use one copy.

`MaxModelLenCapacityError` names the resource, region, node, rank, required and
available pages/bytes, and estimated feasible length. Each resource permits
`floor(available_pages / G) * P` tokens. Auto-fit chooses the smallest of these
resource bounds and the model context. A capacity below 2 tokens still fails.

The GPU budget input is `kv_plan.provisional_pool_gb(total_gb, gpu_memory_frac,
used_gb, floor_gb=None) = total_gb * gpu_memory_frac - used_gb`, measured with decode
weights resident. The tightest rank sets the common pool size. Startup freezes
this budget in every mode, before any graph capture. The late post-capture
resizing hook is therefore inactive for these deployments. The provisional
pool retained by persistent phase instances must also support `L`. Phase switches retain the existing destruction or
fixed-address unmapping lifecycle; persistent phase instances retain buffers.

The worker publishes the verified `max_model_len` before signalling readiness.
The scheduler consumes that publication before HTTP readiness. `GET /v1/models`
and `GET /v1/models/{model_id}` read the current scheduler value on each call,
including after worker restart. Both `max_model_len` and the compatibility
field `max_context_length` report `L`; an unpublished generation returns 503.

After tokenization, a prompt with at least `L` tokens fails on its own. Batch
output uses `response: null` and an `invalid_prompt` error with
`status_code: 400`; other requests continue. Turns return HTTP 400. Budget
precedence is `max_completion_tokens`, `max_tokens`, batch `max_decoding_length`,
then `L - prompt_length`. Explicit budgets are bounded by the remaining context
before building an admission entry. Every entry carries `input_ids` as a flat
array and a required `max_tokens`. Text prompts use int32.

Chat messages accept strings or lists of text, image_url and image parts.
Model-owned media prepared by the single or batched chat hook gets a
private prefix namespace per admission, shared across ranks. For image
requests without a chat preparation hook the tokenizer must expose
`process_multimodal(messages, add_generation_prompt=True, **template_kwargs)`.
It expands the prompt before the context check and returns a mapping of CPU
tensors. Flat int64 `input_ids` and `token_types` align token by token
(-1 for text, nonnegative for image tokens). Each image has an int64
`grid_thw` triple. BF16 or FP32 `pixel_values` has one row per image or
one row per patch in grid order. The scheduler passes the expanded int64
IDs and token types separately and keeps the other fields, including any
`mrope_delta`, in `multimodal_inputs`. A missing processor rejects the
request before it reaches the intake pool.

Chat content can include inline images and videos. The server validates
sources and replaces each video with an RGB frame list in `video` and a
`DecodedVideo` in `video_metadata`. The tokenizer's `prepare_chat_inputs`
or `process_multimodal` expands media before the context check. A video
processor returns CPU input IDs, aligned int64 token types and a media
mapping. The scheduler records media order, video digests and sampling
metadata in that mapping. Admission carries the content digest alongside
the processor output so prefix reuse can distinguish identical token IDs.

This change does not replace mode-dependent decode padding or the existing
fraction-based slack with a measured eager transient reservation. That requires
a startup forward protocol at the per-rank cap for every model, including lazy
graph capture and allocations outside the tensor allocator. Until then, the
startup check proves the KV length contract against the measured pool budget;
it is not a measurement of every later eager allocation.

The same publication carries `startup_transient`: per flavor (`eager`,
`capture`), the maximum over ranks of the device memory the startup decode
configure costs above steady state, measured right after the pool is sized
(`batchgen/worker/startup_transient.py`). The scheduler requires it with
`max_model_len`, and `/v1/models` reports it. It is report-only: the pool
budget does not deduct it. A flavor the deployment cannot measure is published
with an `unavailable` reason instead of a value: eager needs a model-provided
cap-sized synthetic decode step, and capture is measured only where the
lifecycle captures at startup.

The same publication carries the cohort's `code_identity` and `cohort` (the
restart epoch that spawned it). Local rank 0 of each node computes the
identity at the top of its start-up, before the model build
(`batchgen/worker/code_identity.py`), because a worker restart re-imports
Python from disk and the server process cannot see what the new cohort
imported. `source=git`: the commit of the work tree holding the `batchgen`
package and whether that tree differs from it (one `git status` per cohort
start); `source=none`: no git metadata beside the package (an installed
package records no revision). Anything git cannot answer is revision
`unknown` with a fixed reason. `WorkerManager.record_code_identity` logs one
line per generation and node before the scheduler marks the deployment ready:

    [CODE_IDENTITY] generation=<G> node=<N> source=<git|none> revision=<commit|unknown> dirty=<true|false|unknown> reason=<reason|->

`GET /v1/workers/status` reports `code_identity` (`source`, `revision`,
`dirty`, `reason`) for the current generation. While a restart is in flight
the outgoing generation is still current, so its identity stays reported next
to state `restarting`; after a failed restart it is null. The identity names a
revision, never a directory.

The layout is resolved before the model manager is built. Each family's
planner resolves the two phase layouts from the planned config and the world
size and stores them as `Basic_Config.server_layout`; the worker checks that
layout against the family's implemented table (`SUPPORTED_LAYOUTS`) before it
constructs the manager, and refuses a manager that was built for another
layout right after construction and again when the report is snapshotted.

The publication also carries the cohort's `server_config`
(`batchgen/worker/server_config.py`): that parallel layout per phase
(`batchgen/contracts/parallel_declaration.py`; a model whose family plans no layout
is refused at start, by name, before its manager is built), the
CUDA-graph flag with the owning model's installed or captured bucket ladder, the host- and device-KV
pool sizes and page counts, the GPU memory fraction and the derived
scheduling capacity. Local rank 0 of each node snapshots it while the decode
pool and captured graphs are live (`_snapshot_server_config`, before the
startup switch to prefill), and `WorkerManager.record_server_config` logs one
line per generation and node before the scheduler marks the deployment ready:

    [SERVER_CONFIG] generation=<G> node=<N> prefill_attn=<slot> prefill_moe=<slot> decode_attn=<slot> decode_moe=<slot> cuda_graphs=<on|off> graph_buckets=<b1,b2,...|none> host_kv_gib=<G.GGG> host_kv_pages=<P> device_kv_gib=<G.GGG> device_kv_pages=<P> gpu_memory_frac=<F> max_pool=<N> num_layers=<L> num_layers_full=<L>

where `<slot>` is `none` or a `scheme:residency` token whose
sharded schemes carry their group width: `dp:streamed`, `tp8:resident`,
`ep8:partial`. `num_layers` is the layer count the engine serves and
`num_layers_full` the checkpoint's; they differ only under
`--debug-num-layers`.

# Events after readiness

A rank reports ready once every deliberate kernel compile and CUDA-graph
capture has run. As it does, the worker arms the post-readiness record
(`batchgen_kernels/post_readiness.py`, armed in
`arm_late_compile_guard_at_readiness` for every model) and logs

    [POST_READINESS] rank=<R> armed: ...

From then on each Triton compile, each DeepGEMM compile reported by the
late-compile check and each completed decode graph capture logs one line and
is counted per process:

    [POST_READINESS] rank=<R> kind=<triton_compile|deepgemm_compile|graph_capture> count=<N> total=<T> where=<text>

A log without a `kind=` line had none of these after readiness. The record
only reports; whether an event raises is the reporting site's own policy.

# Layer truncation (`--debug-num-layers`)

`--debug-num-layers N` is an internal bring-up option: the server loads and
serves only the first N transformer layers, and its outputs are meaningless.
The effective layer count is resolved once, where the model's config is parsed
(`batchgen/config/layer_truncation.py::apply_layer_truncation`), and every
consumer reads it from that config. `validate_server_args` refuses the flag by
name with `--distributed-weight-config` and with `--enable-prefix-cache`; a
model whose initializer did not resolve it refuses it at worker start. A run
whose `[SERVER_CONFIG]` line has `num_layers` below `num_layers_full` is not a
valid result of the model.

# Prefill MoE mode (`--prefill-moe-mode`)

The prefill MoE mode is a prefill-phase parameter chosen once per server:
`--prefill-moe-mode {streamed,resident_ep}` on models that declare prefill
MoE modes (Kimi-K3), default `streamed`. With streamed experts the ranks one
expert partition spans are `--prefill-moe-ep` (1 or the 8-rank attention
group), by default what the weight topology needs. The retired value
`streamed_sp8` is refused at argument parsing with its replacement
(`--prefill-moe-mode streamed --prefill-moe-ep 8`). Every prefill wave of the server runs that one mode; no
batch or debug flag changes it. The model's strategy manager validates the
mode against its topology at construction and refuses an impossible one by
name at startup; a model without prefill MoE modes refuses the flag.
`resident_ep` can be combined with `--enable-prefix-cache` only on models
that declare resident-EP prefix-pool support (`prefix_reuse_supports_resident_ep`,
such as `hy_v4_vl`); for all other models `validate_server_args` refuses the
pair by name.

# Decode EPLB mode (`--decode-eplb-mode`)

`--decode-eplb-mode {off,fixed}` (default `off`) and optional `--decode-eplb-map <path>`
configure opt-in fixed decode Expert Parallel Load Balancing (static expert placement
and optional redundant expert replicas). `--decode-eplb-map` requires `--decode-eplb-mode fixed`
and an existing regular file. The two values travel parser -> `ServerArgs` -> worker
arguments -> `BasicConfig`; workers refuse `--decode-eplb-mode != off` loudly at startup
unless the model's strategy manager declares `supports_decode_eplb() -> True`.

# Layout group sizes (`--<phase>-attention-tp`, `--<phase>-moe-ep`)

`--prefill-attention-tp`, `--prefill-moe-ep`, `--decode-attention-tp` and
`--decode-moe-ep` ask for the group sizes of the server's parallel layout:
the ranks one attention shard group or one expert partition spans, per
phase. Unset, a group size is the model's default for the machine. The four
values travel parser -> `ServerArgs` -> worker arguments -> the model
initializer's input arguments. The worker resolves the layout right after
it builds the model manager and then checks every given flag against it: a
flag is honoured or refused by name, never ignored
(`batchgen.contracts.parallel_declaration.check_requested_group_sizes`). A model family that
consumes a flag validates it itself (Kimi-Linear runs one attention group
for both phases, so its two attention flags must agree).

# Debug state

Debug switches are server-level (`batchgen/contracts/server_debug_state.py`; the registry is
assembled as `config.model_registry.DEBUG_KEY_REGISTRY`). `WorkerManager`
owns the current `DebugState` on node 0. `GET/POST /v1/admin/debug-state`
(`http_server.py`) reads and changes it: a phase-entry key is published on
the admission queue (`WorkerManager.publish_debug_state`) and adopted by the
workers at the next prefill wave or decode entry; a re-warm key needs
`rewarm: true` and goes through `restart_workers`. Every pool start carries
the state in the workers' launch arguments (`_spawn_workers`); rank 0
broadcasts it to every rank before the worker is built, so it is in force for
the start-up warm-up on every node. A batch or turn
that carries `batchgen_debug` is refused with HTTP 400
(`io_struct.batchgen_debug_refusal`); a batch stored before the refusal
existed fails in `BatchScheduler._process_batch` before any request reaches a
worker.

# Batch request counts

`BatchObject.request_counts` (`total`, `completed`, `failed`) is decided per
request in one place, `BatchScheduler._record_pool_result`, which every batch
request result passes through (worker completions and admission rejections). It counts the result
on the `SchedulingPool` tracker (`record_request_result`, once per request;
an `error` result is failed) and only then writes the output item, so the
output file and the counts cannot diverge. `total` is persisted at
registration. While the tracker exists, `with_live_request_counts` serves its
live counts on `GET /v1/batches`, `GET /v1/batches/{id}` and cancel; the
completed and failed transitions persist the tracker's final counts. Startup
recovery (`StorageManager.fail_orphaned_batches`) rebuilds completed/failed of
an orphaned batch from its incremental output items. Records written before
the field existed load with zero counts.


# Batch token logprobs

`/v1/completions` (`logprobs: int`, `0..8`) and `/v1/chat/completions`
(`logprobs: bool`, `top_logprobs: int`, `0..8`) accept opt-in per-token
logprob requests on the batch API (`io_struct.py`, `batch_scheduler.py`).
When requested, `BatchGenWorker` tracks per-sequence `TokenLogprobHistory`
(`batchgen/worker/token_logprobs.py`), staging top-k device-to-host readbacks
alongside sampled tokens, committing only accepted trajectory steps, merging
sparse histories across migrations on rank 0, and formatting OpenAI-compatible
`logprobs` payloads in the batch output item. Requests without `logprobs`
allocate no per-request logprob state.

# Server Change-Routing Table

Every server-layer (`batchgen/server/`, L1) module is forbidden from importing
`batchgen.models.*` directly. Model-specific wiring flows exclusively through
`batchgen/worker/engine/composition_root.py` and typed interfaces in `batchgen/contracts/`.

| Change / Concern | Owning Module | Lifetime |
|------------------|---------------|----------|
| HTTP application, server arguments and watchdog exports | `batchgen/server/__init__.py` | `stateless` |
| Server-side registry of interactive agent turn sessions and lifecycle state | `batchgen/server/agent_sessions.py` | `process` |
| Batch and turn scheduling, tokenization, admission, and recording pool results and request counts | `batchgen/server/batch_scheduler.py` | `process` |
| Compatibility export for `detect_gpu_arch` | `batchgen/server/gpu_arch.py` | `stateless` |
| Thread-safe health state shared by watchdogs and `/health` | `batchgen/server/health.py` | `process` |
| HTTP API, including `/v1/models`, `/v1/workers/*`, and `/v1/admin/debug-state` | `batchgen/server/http_server.py` | `process` |
| Capacity-limited priority-partitioned pool of raw incoming batch requests | `batchgen/server/intake_pool.py` | `process` |
| Pydantic HTTP request/response schemas and batch object builders for the server API | `batchgen/server/io_struct.py` | `stateless` |
| Level-1 prefix-affinity and imbalance-capped LPT routing across fixed-capacity worker islands | `batchgen/server/island_router.py` | `process` |
| Client connection and requests to the standalone parameter server | `batchgen/server/parameter_server_client.py` | `process` |
| Process cleanup, worker signal exports, hugepage sizing, and host-weight byte budgets from `batchgen/models/host_weight_budgets.py` via the composition root | `batchgen/server/process_utils.py` | `stateless` |
| Multi-node coordinated worker-pool restart protocol over the control store | `batchgen/server/restart_coordinator.py` | `process` |
| Immutable run identity and shared-memory/IPC namespace names for one server instance | `batchgen/server/runtime_identity.py` | `process` |
| Validation and lifetime ownership of launcher-transferred GPU lane leases | `batchgen/server/runtime_lease.py` | `process` |
| Host-local flock lifetime locks preventing conflicting BatchGen runtimes | `batchgen/server/runtime_locks.py` | `process` |
| Fixed-capacity pool of tokenized sequences and active batch trackers awaiting worker admission | `batchgen/server/scheduling_pool.py` | `process` |
| CLI parsing and validation, CUDA graph policy, and distributed-store preflight via `ModelLaunchCapabilities` and the composition root | `batchgen/server/server_args.py` | `process` |
| Persistent batch/file metadata, output files, and orphaned-batch recovery | `batchgen/server/storage.py` | `process` |
| Route registration for `/v1/turns` and `/v1/sessions` | `batchgen/server/turn_api.py` | `stateless` |
| Re-export shared watchdog timers | `batchgen/server/watchdog.py` | `stateless` |
| Distributed weight store staging, NUMA interleave, `use.lock`, `COMPLETE` publication, and run/resident lifecycle via `DistributedWeightStoreAdapter` | `batchgen/server/weight_store_staging.py` | `process` |
| Worker supervision, parameter-server and host-KV bootstrap, rollback, restart, and teardown. Parameter server construction lives in `batchgen/models/composition.py` | `batchgen/server/worker_manager.py` | `process` |
| Re-export the node-local worker readiness signal | `batchgen/server/worker_readiness.py` | `stateless` |

## Decode admission options

`--decode-page-crossing-reserve` accepts 0 (default) or 1. The retired
`--initial-gpu-page-buffer`, `--extension-gpu-page-buffer` and
`--decision-frequency-pages` and `--decode-schedule` options are refused with
a deprecation error before startup. Exact per-step admission is always active.

The live HTTP entrypoint is `python -m batchgen.launch_http_server`. Per-step
decoding and exact admission are always active; vanilla requires no enable flag.
Single-rank control is local; multi-rank control uses side-stream NCCL.

`--speculative-algorithm {dflash,dfly,eagle3,mtp}` selects a registered provider.
Every provider requires `--speculative-num-tokens N`, a positive draft-token
count excluding the bonus token (maximum verify width is `N + 1`).
`eagle3` and `dflash` also require `--speculative-draft-model PATH`: a local
checkpoint directory containing `model.safetensors` and `config.json`, or a
weights file with adjacent `config.json`. The config must declare
`hidden_state_layers` and the provider's dimensions; requested depth cannot
exceed its `max_draft_k` (EAGLE-3) or `block_size - 1` (DFlash).

External providers support GPT-OSS-120B, GLM-5.3 (including FP8), HY4 and
Kimi-K3.1 (including Pro). Native `mtp` supports GLM-5.3 (including FP8);
native `dfly` supports HY4. Both use target-checkpoint heads and reject
`--speculative-draft-model`. Native head weights and capabilities must also
be present in the target checkpoint.

The parser validates `ServingSpecSettings` through the composition root before
starting workers. `WorkerManager` propagates the algorithm, checkpoint path,
draft count and page-crossing reserve into `BatchGenWorkerArgs`; worker startup
resolves those same settings and exact admission widths before model creation.
Unsupported combinations and orphan speculative options fail explicitly.
HTTP requests and the batch scheduler do not override this launch configuration.
