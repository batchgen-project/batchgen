# Worker Control Plane (`batchgen/worker/`)

`batchgen/worker/` implements the decoupled worker control plane behind explicit,
statically enforced module boundaries (`MODULE_CONTRACT`: `purpose`,
`state_lifetime`, `owned_mutable_state`, `allowed_collaborators`).

`BatchGenWorker` (`batchgen/worker/engine/batchgen_worker.py`) is the worker process facade:
it bootstraps and wires single-owner state stores and stateless/phase/round
engines, and orchestrates top-level prefill/decode loops. Domain logic, state
mutation, and cross-rank collectives live in their single owning modules below.

## Worker Control-Plane Change-Routing Table

Before editing any worker control-plane behavior, locate the single owning
module in the table below. Do not scatter ad-hoc helpers or duplicate mutable
state across module boundaries.

| Change / Concern | Owning Module | Lifetime | Boundary Notes |
|------------------|---------------|----------|----------------|
| Host-authoritative speculative target feature retention | `batchgen/worker/spec_tap_store.py` | `process` | CPU histories survive eviction; device copies are disposable |
| Composed speculative serving protocol adapter | `batchgen/worker/spec_serving_stepper.py` | `round` | Injected provider; exact retired counts drive host KV append |
| Installed vanilla forward protocol adapter | `batchgen/worker/vanilla_stepper.py` | `round` | Constructed through the composition root; receives explicit forward arguments |
| Asynchronous CPU completion and sparse logprob fan-in to rank zero | `batchgen/worker/completion_delivery.py` | `process` | Point 2 delivery precedes physical KV reclamation; dedicated CPU group |
| Engine namespace | `batchgen/worker/engine/__init__.py` | `stateless` | No launch on import |
| State namespace | `batchgen/worker/state/__init__.py` | `stateless` | No allocation on import |
| Worker startup, phase orchestration and runtime assembly | `batchgen/worker/engine/batchgen_worker.py` | `process` | Coordinates rank-local engines and state owners |
| Model provider and decode-step factories for server and worker startup | `batchgen/worker/engine/composition_root.py` | `stateless` | Exposes model and speculative registries through typed interfaces |
| Process entry, worker supervision and ordered shutdown | `batchgen/worker/engine/server_worker_main_loop.py` | `process` | Only worker module that constructs the facade |
| Page-boundary scheduling, rank reports and adaptive chunk sizing | `batchgen/worker/engine/continuous_batching.py` | `batch` | Computes plans from supplied metadata |
| CPU token pages and per-turn metadata | `batchgen/worker/state/query_book.py` | `process` | Manages fixed-budget storage in the node's trajectory pool |
| Batch-local query entries | `batchgen/worker/state/query_slots.py` | `batch` | Owns the local entry mapping and delegates slot identity to SequenceTable |
| Parent-death protection and termination signals | `batchgen/worker/process_lifecycle.py` | `process` | Installs worker signal handlers and arms Linux parent-death protection |
| Node-local startup notification | `batchgen/worker/readiness.py` | `stateless` | Local rank zero sets the manager's readiness event |
| Shutdown deadline, probe interface and drain outcome | `batchgen/worker/quiesce_types.py` | `stateless` | Shared by rank synchronization and DMA |
| Admission collaborator interfaces | `batchgen/worker/protocols.py` | `stateless` | Structural types for injected KV operations |
| Worker process watchdogs, startup-phase reporting, manager hook/phase contract verification, ordered runtime teardown | `batchgen/worker/worker_lifecycle_engine.py` | `process` | CPU-importable; `server_worker_main_loop._shutdown_worker_runtime` delegates here |
| Immutable rank/world/node/decode-group identity & ownership predicates | `batchgen/worker/rank_context.py` | `process` | Pure value object + predicates (`owns_sequence`, `owns_host_kv`) |
| Node-shared memfd allocation & int64/tensor IPC helpers | `batchgen/worker/node_memory_allocator.py` | `process` | CPU-importable leaf; breaks `batchgen_worker <-> replica_transport_engine` cycle |
| Weight replica transport & cross-node synchronization | `batchgen/worker/replica_transport_engine.py` | `phase` | Never imports `batchgen_worker` |
| Probe-driven async collectives and CUDA stream drains | `batchgen/worker/bounded_collective.py` | `stateless` | Caller-owned deadline/shutdown probe; stream drain precedes device staging |
| Rank collectives, decode MoE rank counts, cohort shutdown probe | `batchgen/worker/rank_sync_engine.py` | `process` | No KV/DMA ownership (`RankSync <-> KV` cycle eliminated) |
| Prefix-reuse sequence states, pool pseudo-sids, digest cache, credit latches and context-based metric helpers | `batchgen/worker/prefix_reuse_state.py` | `process` | Single writer of prefix sequence states |
| Decode CUDA-graph state handles, capture-once guard, model-agnostic capture orchestration | `batchgen/worker/graph_runtime.py` | `process` | Model-specific capture/replay lives on `ModelCudaGraphAdapter` |
| Active local sequence index table, slot mapping, monotonic row epoch | `batchgen/worker/state/sequence_table.py` | `batch` | Single writer of `_row_epoch` and local-to-UUID slot bindings |
| Trajectory token buffers, slot allocation/release, decoded-token slices, frontier mirror | `batchgen/worker/state/trajectory_store.py` | `process` | Single writer of trajectory buffers and pass mirrors |
| Completion detokenization, usage accounting, logprobs attachment, IPC result delivery | `batchgen/worker/completion.py` | `phase` | CPU-importable; `CompletionOutlet` owns result framing and delivery |
| Opt-in per-sequence top-k token logprob readback history | `batchgen/worker/token_logprobs.py` | `batch` | Zero allocation when `logprobs` is not requested |
| Phase-scoped decode context lifecycle & GPU-KV rebind / active-phase invariants | `batchgen/worker/phase_runtime.py` | `phase` | Single writer of `held_decode_phase_context`; refuses mid-phase GPU-KV rebind |
| Frozen admission context bundles (`RankFacts`, `SchedulingState`, `DecodePhaseContext`, `PrefillPhaseContext`) | `batchgen/worker/admission/context.py` | `phase` | Frozen dataclasses; no behavior |
| Rank-local GPU KV residency set (`mark_resident`, `drop`, `drop_all`) | `batchgen/worker/gpu_residency.py` | `phase` | Single writer of GPU-resident sequence UUIDs |
| GPU/host KV capacity sizing, watermarks, migration, and host-KV page states | `batchgen/worker/kv_capacity_state.py` | `process` | Single writer of KVCapacityState |
| Rank-local prefill wave, admission selection, pool configuration, and weight stream fingerprint state | `batchgen/worker/prefill_state.py` | `phase` | Single writer of PrefillRuntimeState |
| Rank-local round-scoped decode counters, active batch sizing, rank sync widths, replay metadata, and staging buffers | `batchgen/worker/decode_state.py` | `round` | Single writer of DecodeRuntimeState |
| Serve-group (`G>1`) host-KV, prefix-state, segment, KDA record, and trajectory mirror collective | `batchgen/worker/prefill_mirror.py` | `phase` | CPU-importable; unconditional `all_gather_object` outside leader branch |
| Prefill wave planning, pool construction, chunk execution, prepacked prefill driver | `batchgen/worker/prefill_engine.py` | `process` | Process-lifetime engine bound directly to PrefillRuntimeState & state owners |
| GPU/host KV capacity sizing, watermarks, migration planning/execution, host-KV reclaim | `batchgen/worker/kv_capacity_engine.py` | `process` | Receives `pool_segment_pages` by value (`Prefill <-> KV` cycle eliminated) |
| Step observability, prefix-cache metrics, host-resource fields, drain telemetry | `batchgen/worker/step_observability_engine.py` | `process` | Owns Nsight capture window counters & phase clock; exposes `emit_prefix_cache_metric_for_ctx` |
| Decoupled GPU decode wave driver, step replay, deferred readback/sampling harvest | `batchgen/worker/decode_engine.py` | `stateless` | Pure functions over `DecodeRoundDeps` direct single-writer owners; zero worker references |
| Round-owned async H2D/D2H DMA channel & cohort-shutdown quiesce | `batchgen/worker/async_dma_channel.py` | `round` | Owns `DecodeRoundAsyncChannel` and `quiesce_decode_for_cohort_shutdown` |
| Per-step integer vote transport and replica consensus | `batchgen/worker/step_control_transport.py` | `round` | L3; local for one rank, side-stream NCCL for multiple ranks; one preallocated in-flight slot; non-blocking polling; waits only at explicit boundaries. |
| Per-step CPU overlap bounds, completion delivery and lazy reclamation | `batchgen/worker/per_step_overlap_controller.py` | `round` | L3; identities and epochs guard every transition; physical release follows consensus and forward plus both offload events. Injected actions follow the fixed control order. |
| Per-step runtime control | `batchgen/worker/step_scheduler.py` | `round` | Bind runtime rows to per-step votes, retired token counts and non-blocking native offload fences. |
| Resident device sampling-parameter tensors & cast host decisions | `batchgen/worker/sampling_residency.py` | `round` | Rebuilds only on composition/row epoch change |
| Depth-1 deferred sampled-token readback ring & CUDA events | `batchgen/worker/deferred_readback.py` | `round` | Overlaps decode step replay with host harvesting |
| Admission transition API exports | `batchgen/worker/admission/__init__.py` | `stateless` | Re-exports transition types and their application API |
| Request intake and prefix rank packing | `batchgen/worker/admission/intake.py` | `stateless` | Intake calls the decode DP group assignment callback. Placement branching lives in `batchgen/worker/engine/batchgen_worker.py`. |
| Prefill wave candidate selection under node host-KV budgets | `batchgen/worker/admission/prefill_selection.py` | `stateless` | Pure admission policy with AST-verified `MODULE_CONTRACT` |
| Decode entry batch selection from live collective capacity | `batchgen/worker/admission/decode_entry.py` | `stateless` | Pure admission policy with AST-verified `MODULE_CONTRACT` |
| Page-boundary completion, extension, eviction, ON_HOLD, and async load planning | `batchgen/worker/admission/boundary_planner.py` | `stateless` | Pure admission policy with AST-verified `MODULE_CONTRACT` |
| Page-boundary plan execution | `batchgen/worker/admission/boundary_executor.py` | `stateless` | Stateless executor; receives the KV engine and page dispatch callback explicitly |
| Status-transition plan vocabulary (`StatusEdge`, `TransitionPlan`, `apply_or_raise`) | `batchgen/worker/admission/plan.py` | `stateless` | Single vocabulary for `SequenceBatch` status changes |
| Tensor-based cross-rank completion & decode-UUID synchronization (`SyncCoordinator`, `CollectiveBackend`) | `batchgen/worker/sync.py` | `stateless` | Collective backend injected via protocol; AST-verified `MODULE_CONTRACT` |
| Pure rank-0 page-boundary scheduling decisions | `batchgen/worker/boundary.py` | `stateless` | Pure boundary policy helper |
| Worker cohort imported source revision identity (`CodeIdentity`) | `batchgen/worker/code_identity.py` | `process` | Computed once at cohort startup |
| Pure GPU-capacity-bounded decode batch admission selection | `batchgen/worker/decode.py` | `stateless` | Pure decode selection & capacity reduction |
| One-shot decode profile capture state machine (`DecodeProfileCapture`) | `batchgen/worker/decode_profile.py` | `round` | Armed via server debug state |
| Conflict-free cross-node host-KV migration round grouping | `batchgen/worker/host_rebalancer.py` | `stateless` | Pure round grouper |
| Pure UUID / local-slot / global-index lookup helpers | `batchgen/worker/indexing.py` | `stateless` | Pure index mapping helpers |
| Worker-side per-sequence KDA recurrent host-record lifecycle helpers | `batchgen/worker/kda_lifecycle.py` | `stateless` | Explicit store parameter; no hidden worker state |
| Read-only KV stats facade, page-table capacity math, pool/watermark/migration planning | `batchgen/worker/kv_manager.py` | `stateless` | Pure planning + backend protocol |
| Frozen cross-node host-KV migration value types (`MigrationOp`, `HostKVStats`) | `batchgen/worker/kv_migration_types.py` | `stateless` | Pure frozen dataclasses |
| Pure host/GPU KV capacity arithmetic and per-node capacity verdicts | `batchgen/worker/kv_plan.py` | `stateless` | Pure arithmetic |
| Pure host-KV-capacity-bounded prefill wave selection | `batchgen/worker/prefill.py` | `stateless` | Pure prefill candidate selection |
| Immutable worker cohort runtime configuration snapshot (`ServerConfig`) | `batchgen/worker/server_config.py` | `process` | Published at startup readiness |
| Shared-prefix refcounted capacity accounting ledger | `batchgen/worker/shared_prefix_charge.py` | `phase` | Tracks charged prefix pages and reference counts per resource |
| Lock-free shared startup phase reporter & watchdog | `batchgen/worker/startup_phases.py` | `process` | Shared between server and workers |
| Startup decode transient device memory measurement (`StartupTransient`) | `batchgen/worker/startup_transient.py` | `process` | Measured once at startup |
| Continuous-decode forward CUDA-event timing ring (`ForwardEventRing`) | `batchgen/worker/step_timing.py` | `round` | Drives rank-0 decode heartbeat timing |
| Pure-data `StepPlan` assembly and shadow-mode verification over store snapshots | `batchgen/worker/step_plan_bridge.py` | `stateless` | Zero-`torch` bridge over `contracts.step_plan` and `kv_plan` |
| Streamed weight-pass scope lifecycle, carry-over, abort, and per-scope totals (`WeightPasses`) | `batchgen/worker/weight_passes.py` | `process` | Pure Python owner of `WeightPasses` / `_WeightPasses`; zero model names |

## Admission page geometry

`BatchGenWorker.page_size` is resolved from the installed `HostKVModelProfile`
at initialization and passed unchanged into `RankFacts.page_size`. The worker's
`REPETITION_NGRAM_CHECK_INTERVAL` remains 64 tokens, independent of KV geometry.
Per-step consensus replaces the legacy decision interval. Host growth reserves
three maximum step widths; GPU reservations cover the exact next-write endpoint.
The overlap schedule is shared by vanilla and speculative decoding. A unit-width
readback has no accepted-count tensor or count copy. Removed buffer/interval
options are rejected before startup; there is no synchronous scheduler toggle.

## Boundary Rules (Enforced Statically)

1. **Facade import direction.** Only the process entry point in
   `engine/server_worker_main_loop.py` imports `engine/batchgen_worker.py`.
   State owners and execution modules take explicit inputs.
2. **Zero model-family imports in `batchgen_worker.py`:** Model-specific
   attention, sparse-index, dispatch-trace, and timing hooks belong in
   `batchgen/contracts/model_hooks.py` (`MODEL_HOOK_SIGNATURES`) and are verified at
   worker startup across every registered `ParallelStrategyManager`.
3. **No responsibility cycles:**
   - `RankSyncEngine` does not own decode DMA quiesce (`async_dma_channel.py` owns it).
   - `KVCapacityEngine` does not call back into `PrefillEngine` (`pool_segment_pages` is passed by value).
4. **No dual runtime paths and no silent fallbacks:** Every migration
   switches production directly to the single owning module and fails loudly on
   contract violations.
5. **`MODULE_CONTRACT`:** Every core module declares `purpose`,
   `state_lifetime` (`process` | `batch` | `phase` | `round` | `stateless`),
   `owned_mutable_state`, and `allowed_collaborators`.

## Decode graph lifetime

`GraphRuntime` tracks `cuda_graph_manager` and `whole_model_segment` alongside
provider-owned verify graphs. `record_capture(owner=None)` remembers the live
worker fields and counts the capture. A provider registers a frozen
`CapturedGraphOwner(name, is_alive, release)` with a unique name and a live
graph. `CapturedGraphOwner.verify(name, provider)` reads the provider's
`has_captured_verify_graphs` on each probe and binds its `release_verify_graphs()`.

On decode-to-prefill transitions, `_phase_exit_mode(live, desired)` selects
`ExitMode.SUSPEND` only when the manager holds the instance and both
`prefill_moe_mode` and `profile_overrides` are unchanged. After capture,
`assert_state_kept(context="phase", *, rank)` requires every recorded field and
owner to survive. Persistent phases keep the KV region mapped. Other suspended
instances release the KV pool.

Speculative decode skips vanilla graph capture at wave configuration.
`_prewarm_startup_spec_graphs(*, can_suspend=True)` requires a resumable decode
instance if the manager requests verify graphs (`verify_graphs_requested`) or
the speculative runtime captures them. Without it, the worker rejects the
manager request up front or releases a new runtime capture before raising.
Eager verification alone permits `ExitMode.RETIRE`.

On retirement, release graphs before freeing model storage or destroying the
KV pool. Replay uses captured addresses and the adapter context retains static
KV buffers. `release_decode_instance()` releases providers, checks that none
remain live before discarding their probes, clears worker graphs, releases the
adapter context and resets the capture count last. The worker then checks
`assert_no_live_graphs(context, *, rank)` on exit from decode.
Shutdown calls `drop_refs_for_shutdown()`
after engine termination and before dropping model, KV, buffer and state
references. It applies the same provider release check.

## DMA and rollback lifecycle

In `core/KV_Storage/host_paged_kv_worker_view.h`, copy tasks arm
`CopyStreamDrainGuard` before enqueue. `SynchronizeWithEvent` disarms it only
after event recording and synchronization succeed. On an armed exit the
destructor calls `cudaStreamSynchronize(stream)` before the future reports
failure. If that drain fails, tracked resources stay alive for the process
lifetime because DMA may still reference them.

`DecodeRoundAsyncChannel` retains append tasks, their tensors, deferred wait
errors, and async-load pointers through shutdown. Deferred/readback drains
receive a cohort shutdown probe; an aborted `WaitOutcome` leaves the channel
intact for bounded quiesce and prevents token consumption. The worker facade
returns that outcome to shutdown-aware drains and preserves integer counts for
callers without a probe. Fatal main-loop exits log and flush the original
traceback before quiescing any pending work or deferred errors.

The boundary executor registers a dual load's primary task and full pointer
bundle before auxiliary launch, then upgrades the channel to the composite
task. Auxiliary launch failures leave the primary with the round owner for
bounded quiesce. Round finish and successful quiesce also clear pointer-only
loads, which have keepalives but no task.

`SharedPrefixLedger.savepoint()` snapshots reference counts for a charge-only
window. No `release()` may interleave before `rollback()`; the snapshot does not
restore released allocations or their page geometry.

## Direct CPU Verification Entrypoints

Core worker modules are directly testable on CPU without CUDA or `triton`:

- `tests/worker/test_lifecycle_teardown_order.py`
- `tests/worker/test_wave1_state_stores.py`
- `tests/worker/test_wave1_comm_replica.py`
- `tests/worker/test_wave2_kv_binding_migration.py`
- `tests/worker/test_wave2_dma_quiesce.py`
- `tests/worker/test_wave2_prefill_admission_mirror.py`
- `tests/worker/test_wave2_prefill_mirror.py`
- `tests/worker/test_wave3_graph_model_hooks.py`
- `tests/worker/test_wave3_phase_runtime.py`
- `tests/worker/test_wave3_facade_convergence.py`
- `tests/worker/test_admission_module_contracts.py`
- `tests/worker/test_engine_methods_take_no_worker.py`
- `tests/worker/test_worker_capturing_closures.py`
- `tests/worker/test_engine_closures_over_the_worker.py`

## Exact decode admission

The shortage vote and boundary allocator use the same sequence page-demand
method. Vanilla sequence counters already include the unretired single-token
advance; variable-width readbacks retire before voting. A vote refuses an
unprojected context. Waiting-candidate page demand is cached by the sequence
pool's scheduling epoch, invalidated on membership/status/ownership changes
and at every decode bind, and compared with live free pages on each step.

Completion/logprob snapshots contribute one flag to the existing control vote.
Only a globally nonempty vote submits a CPU completion collective. The boundary
fence votes again after readback retirement and flushes before membership changes.
Empty steps neither submit nor wait for completion collectives.

The host step timer spans the entire loop iteration, including boundary-only
iterations. Besides the six forward/readback buckets it reports control,
scheduler, completion, boundary and loop time; device forward timing remains
separate. Controller identity tuples and binding checksums change only at bind
or membership/capacity changes. Retired counts and stops update the replica
checksum arithmetically, while batch-wide launch/offload fences stay separate
from immutable confirmed row snapshots.

Decode admission uses the model profile's page size and the maximum per-step
write width. Initial and resumed rows reserve the pages covering
`min(context + width, token_budget)`, plus the configured crossing reserve
(0 or 1 page), capped at the pages covering the token budget. Extensions cover
that endpoint and, when requested, at most one page crossed by the next step.
The old initial/extension buffer sizes no longer control allocation or prefill
host reservations.

Boundary planning reads CPU free-page metadata. Eviction credits only pages
whose reference count is one and removes each victim's own extension demand.
Host growth needed for a later exact resume remains scheduled after GPU
`ON_HOLD`. Speculative draft-page charges use the provider's exact target-pool
page units and are never discounted as shared target prefixes.

An optional sequence lifecycle observer receives stable global sequence ids
on the owning ranks, after completion/eviction releases or load integration.
Launching an asynchronous copy does not emit a resume notification.

### Resident-page safety

For each rank and each GPU pool, let `P` be measured pool pages, `R` the
number of unique resident physical pages (including pending loads and rows
awaiting reclamation), and `F = P - R`. For a row with confirmed context `L`,
unretired advance caps summing to `I`, step width `w`, token budget `B`,
page size `p`, and `A` mapped logical pages, the next write ends at
`E = min(L + I + w, B)` and needs `max(0, ceil(E / p) - A)` new pages.
The configured crossing reserve is included in admission and allocation.

Before another launch, per-step voting either establishes that the mapped
pages cover the write or drains readback and both offload pools and executes
a coordinated boundary. After that drain `I = 0`; exact extension or holding
the row resolves any shortfall before rebinding. Allocation preflights require
physical demand no greater than `F` on every replica and pool. Shared immutable
prefix pages are counted once, writable tails stay private, and eviction
credits only last-reference releases. Pending loads already consume `R`;
logical completion does not release them. Thus allocation preserves `R <= P`,
launches cannot increase `R`, and fenced reclamation can only decrease `R`.
A fixed two-page buffer is unnecessary; next-write headroom remains mandatory.
