"""Startup-only CUDA graph driver for fixed-width Kimi checkpoint verification."""
from __future__ import annotations

import logging
from dataclasses import fields, is_dataclass

import torch

from batchgen.ops.attention.mla import sparse_dispatch
from batchgen.contracts.spec_algorithm import CapturedHiddenStates
from batchgen.cuda_graph.graph_manager import (
    BatchSizeBucketing,
    CUDAGraphManager,
)
from batchgen.eventlog import process as eventlog_process
from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import ResidentEPMXFP4MoELayer

from .cuda_graph_segments import GRAPH_SCRATCH_SEQ_ID, KimiLinearDecodeGraph
from .dsa_decode import KimiDsaGraphStep
from .layer_body import validate_capture_buffers, validate_hidden_capture
from .moe_cuda_graph_segments import (
    K3MoEGraphBufferPool,
    K3MoEGraphSegment,
    k3_moe_graph_buckets,
)
from .spec_kda_validation import storage_id
from .verify_graph_segment import KimiVerifyGraphSegment

MODULE_CONTRACT = {
    "purpose": "Own fixed-width verify graphs, shared scratch and post-replay KV offload staging.",
    "state_lifetime": "phase",
    "owned_mutable_state": ("KimiVerifyGraphRunner.graphs", "KimiVerifyGraphRunner.pool",
                            "KimiVerifyGraphRunner.segment"),
    "allowed_collaborators": (
        "batchgen.ops.attention.mla.sparse_dispatch",
        "batchgen.contracts.spec_algorithm", "batchgen.cuda_graph.graph_manager",
        "batchgen.eventlog.process",
        "batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident",
        "batchgen.models.moonshotai.kimi_linear.cuda_graph_segments",
        "batchgen.models.moonshotai.kimi_linear.dsa_decode",
        "batchgen.models.moonshotai.kimi_linear.layer_body",
        "batchgen.models.moonshotai.kimi_linear.moe_cuda_graph_segments",
        "batchgen.models.moonshotai.kimi_linear.spec_kda_validation",
        "batchgen.models.moonshotai.kimi_linear.serving_modules",
        "batchgen.models.moonshotai.kimi_linear.verify_graph_segment",
    ),
}

logger = logging.getLogger(__name__)
GRAPH_MEMORY_LIMIT_BYTES = 4 * 1024**3
# Retain the default PG object itself so reinitialization cannot reuse its id.
_startup_consensus_group = None


class VerifyGraphUnavailable(RuntimeError):
    """A startup capability miss or a fatal captured-graph runtime violation."""


def tensor_signature(tensor):
    # Match decode's address + geometry contract across virtual-pool remaps.
    return KimiLinearDecodeGraph._tensor_signature(tensor)


def synchronized_verify_rows(model, width):
    """Read the exact host-bound EP maximum shared by tier and bucket selection."""
    if type(width) is not int or width <= 0:
        raise ValueError("verify width must be a positive int")
    binding = getattr(model, "_spec_verify_counts", None)
    if binding is None:
        rows = getattr(ResidentEPMXFP4MoELayer, "max_group_rows", None)
    else:
        counts, rows = binding
        if any(c % width != 0 for c in counts):
            raise ValueError("rank token counts must be exact multiples of verify width")
        if rows is None:
            rows = max(counts, default=0) // width
    if rows is not None and (type(rows) is not int or rows < 0):
        raise ValueError("max_group_rows must be a nonnegative int")
    return rows


def verify_bucket(batch, width, tp_size, num_tokens_per_rank, buckets, *,
                  active_width=None, max_group_rows=None):
    """Choose from the synchronized EP maximum, including empty local groups.

    Exact group rows avoid TP rounding slack. Legacy callers only providing
    the rounded TP token count use the active width to recover an upper bound.
    Captured token geometry always uses the full graph width.
    """
    w_active = width if active_width is None else active_width
    if type(w_active) is not int or not 1 <= w_active <= width:
        raise ValueError("active verify width must lie within the captured width")
    if max_group_rows is not None:
        if type(max_group_rows) is not int or max_group_rows < 0:
            raise ValueError("max_group_rows must be a nonnegative int")
        needed = max_group_rows
    elif num_tokens_per_rank is None or num_tokens_per_rank <= 0:
        # A skipped count binding is a rank-local protocol failure. Falling
        # back here could mix eager and graph EP collective shapes.
        raise RuntimeError("missing synchronized num_tokens_per_rank")
    else:
        needed = (num_tokens_per_rank * tp_size + w_active - 1) // w_active
    if batch > needed:
        raise ValueError("local verify batch exceeds synchronized EP token capacity")
    for bucket in buckets:
        if bucket >= needed:
            tokens = bucket * width
            return bucket, tokens, (tokens + tp_size - 1) // tp_size
    raise VerifyGraphUnavailable(f"global verify batch bound {needed} exceeds max_bucket={max(buckets)}")


def prepare_startup_consensus_group(device):
    """Create the CPU consensus transport before any risky CUDA allocation."""
    global _startup_consensus_group
    if device.type != "cuda" or not torch.distributed.is_initialized():
        return None
    world_size = torch.distributed.get_world_size()
    if world_size <= 1:
        return None
    default_group = torch.distributed.group.WORLD
    cached = _startup_consensus_group
    if cached is None or cached[0] is not default_group or cached[1] != world_size:
        group = torch.distributed.new_group(backend="gloo")
        _startup_consensus_group = (default_group, world_size, group)
    return _startup_consensus_group[2]


def startup_graph_consensus(reason, device, *, buckets=None, group=None):
    """Agree on failures and the exact ladder without allocating CUDA tensors."""
    if device.type == "cuda" and torch.distributed.is_initialized():
        world_size = torch.distributed.get_world_size()
        if world_size <= 1:
            return reason
        if group is None:
            group = prepare_startup_consensus_group(device)
        if group is None or torch.distributed.get_backend(group) != "gloo":
            raise RuntimeError("verify graph startup consensus requires a CPU/Gloo group")
        payloads = [None] * world_size
        torch.distributed.all_gather_object(
            payloads, (reason, None if buckets is None else tuple(buckets)), group=group,
        )
        for rank, (failure, _) in enumerate(payloads):
            if failure is not None:
                return f"rank {rank}: {failure}"
        if buckets is not None:
            ladders = [ladder for _, ladder in payloads]
            if any(ladder != ladders[0] for ladder in ladders[1:]):
                return f"divergent verify graph bucket ladders across ranks: {ladders}"
    return reason


def estimate_verify_static_bytes(*, buckets, width, tp_size, world_size, experts,
                                 intermediate, latent, top_k, hidden, state_row_bytes,
                                 kv_layers, kv_row_bytes, residual_columns, taps,
                                 table_columns, metadata_row_bytes=8, hidden_bytes=2):
    """Exact tensor geometry, excluding borrowed checkpoints and graph-private temporaries.

    ``table_columns`` contains (columns, itemsize) for each distinct primary/aux
    table allocation. Inputs, maps and taps are per bucket; work and staging are
    shared. The MoE terms follow K3MoEGraphBufferPool.setup/_create_view.
    """
    maximum = max(buckets)
    moe_buckets = k3_moe_graph_buckets([b * width for b in buckets], tp_size)
    group = max(moe_buckets)
    local, global_rows = group // tp_size, group // tp_size * world_size
    mtp = (global_rows + 15) // 16 * 16
    pool = (global_rows * latent * 2 + global_rows * top_k * 8
            + local * top_k * 8 + local * latent * 2
            + group * (latent // tp_size) * 2
            + global_rows * tp_size * (latent // tp_size) * 2
            + group * latent * 2 + experts * mtp * (2 * latent + intermediate) * 2
            + global_rows * latent * 4 + local * latent * 4
            + experts * 8 + global_rows * top_k * 4
            + experts * (intermediate // 256 + latent // 256 + 34) * 4
            + len(moe_buckets) * experts * 20)
    shared = maximum * state_row_bytes + kv_layers * maximum * width * kv_row_bytes + maximum * 4 + 4
    per_bucket = 0
    for b in buckets:
        tokens = b * width
        local = (tokens + tp_size - 1) // tp_size
        group = local * tp_size
        maps = (tokens + 1) * (group * 9 + local * 9 + tokens * 9 + 4)
        per_bucket += (maps + tokens * hidden * hidden_bytes * (residual_columns + taps + 1)
                       + b * (16 + metadata_row_bytes + sum(c * size for c, size in table_columns)))
    return pool + shared + per_bucket


class KimiVerifyGraphRunner:
    """One model-wide MoE pool and one layer-sized KDA work tuple.

    Capture is explicit and startup-only. Replay borrows the existing KDA
    checkpoint allocation; it never reallocates it or advances live state.
    """

    def __init__(self, owner, *, width, buckets, metadata, capture_spec, context_factory):
        self.owner, self.width, self.metadata = owner, width, metadata
        model, manager = owner.model.model, owner.kda_state_manager
        self.capture_spec = validate_hidden_capture(len(model.layers), (), capture_spec=capture_spec)
        if self.capture_spec.stream_kind == "attn_res" and not model.use_attn_residuals:
            raise VerifyGraphUnavailable("attn_res capture requires Block AttnRes")
        self.pools = (manager.get_recurrent_tensors(), *manager.get_conv_tensors())
        self.device, self.dtype = self.pools[0].device, owner.embed_tokens.weight.dtype
        if any(pool.dtype != self.dtype for pool in self.pools[1:]):
            raise VerifyGraphUnavailable("model hidden dtype differs from KDA convolution state dtype")
        self.reserved_before = (torch.cuda.memory_reserved(self.device) if self.device.type == "cuda" else 0)
        self.hidden_size = model.config.hidden_size
        if self.capture_spec.hidden_width not in (None, self.hidden_size):
            raise VerifyGraphUnavailable("capture hidden width differs from target")
        self.buckets = tuple(sorted(set(buckets)))
        if not self.buckets or self.buckets[0] <= 0 or width < 1:
            raise VerifyGraphUnavailable("no positive checkpoint verify buckets")
        if self.buckets[-1] * width > manager.get_spec_checkpoint_workspace().capacity_tokens:
            raise VerifyGraphUnavailable("verify buckets exceed reserved checkpoint capacity")
        moes = []
        for layer in model.layers:
            if layer.is_linear_attn:
                attn = getattr(layer.self_attn, "module", layer.self_attn)
                if not getattr(attn, "use_full_rank_gate", False):
                    raise VerifyGraphUnavailable(f"full-rank fused KDA unavailable at layer {layer.layer_idx}")
            moe = getattr(layer, "block_sparse_moe", None)
            if moe is not None:
                resident = getattr(moe, "_resident_ep_moe", None)
                if not isinstance(resident, ResidentEPMXFP4MoELayer):
                    raise VerifyGraphUnavailable(f"non-resident MXFP4 MoE at layer {layer.layer_idx}")
                moes.append((layer.layer_idx, moe, resident))
        if not moes:
            raise VerifyGraphUnavailable("no resident MXFP4 MoE layers")
        _, first, resident = moes[0]
        self.tp_size, self.tp_rank = first.attn_tp_size, first.attn_tp_rank
        if self.tp_size <= 1:
            raise VerifyGraphUnavailable(f"resident MoE graph requires tp_size > 1, got {self.tp_size}")
        for idx, moe, op in moes:
            if (moe.attn_tp_size, moe.attn_tp_rank, op.world_size, op.shard.num_local,
                op.shard.N, op.shard.K_latent) != (self.tp_size, self.tp_rank, resident.world_size,
                    resident.shard.num_local, resident.shard.N, resident.shard.K_latent):
                raise VerifyGraphUnavailable(f"inconsistent resident MoE geometry at layer {idx}")
        if not metadata:
            raise VerifyGraphUnavailable("DSA verify metadata is missing")
        first_kv = next(iter(metadata.values()))
        mla = model.layers[next(iter(metadata))].self_attn
        mla = getattr(mla, "module", mla)
        table_sources = {(key, storage_id(row[key])): row[key]
                         for row in metadata.values() for key in ("page_table", "aux_page_table")}
        row_sources = {(key, storage_id(row[key])): row[key] for row in metadata.values()
                       for key in ("start_positions", "valid_token_widths")}
        columns = ((len(model.layers) + model.config.attn_res_block_size - 1)
                   // model.config.attn_res_block_size if model.use_attn_residuals else 0)
        kv_row_bytes = (first_kv["blocked_k"].shape[-1] * first_kv["blocked_k"].element_size()
                        + mla.indexer.index_head_dim + 4 + self.hidden_size * self.dtype.itemsize)
        self.result_bytes = self.buckets[-1] * width * (
            len(metadata) * kv_row_bytes
            + self.hidden_size * self.dtype.itemsize * (1 + len(self.capture_spec.target_layer_ids)))
        self.estimated_static_bytes = estimate_verify_static_bytes(
            buckets=self.buckets, width=width, tp_size=self.tp_size, world_size=resident.world_size,
            experts=resident.shard.num_local, intermediate=resident.shard.N, latent=resident.shard.K_latent,
            top_k=first.top_k, hidden=self.hidden_size,
            state_row_bytes=manager.per_sequence_state_bytes() // manager.config.num_kda_layers,
            kv_layers=len(metadata), kv_row_bytes=kv_row_bytes,
            residual_columns=columns, taps=len(self.capture_spec.target_layer_ids),
            table_columns=[(t.shape[1], t.element_size()) for t in table_sources.values()],
            metadata_row_bytes=sum(t.element_size() for t in row_sources.values()),
            hidden_bytes=self.dtype.itemsize)
        if self.estimated_static_bytes + self.result_bytes >= GRAPH_MEMORY_LIMIT_BYTES:
            raise VerifyGraphUnavailable(
                f"verify static buffers and one result require "
                f"{self.estimated_static_bytes + self.result_bytes} bytes; limit is 4 GiB")
        self.pool = K3MoEGraphBufferPool(
            world_size=resident.world_size, tp_size=self.tp_size,
            num_local_experts=resident.shard.num_local, intermediate_size=resident.shard.N,
            latent_size=resident.shard.K_latent, hidden_size=self.hidden_size, top_k=first.top_k,
            expert_buckets=k3_moe_graph_buckets([b * width for b in self.buckets], self.tp_size),
            device=self.device)
        try:
            self.moe_segments = {idx: K3MoEGraphSegment(moe, op, self.pool, device=self.device)
                                 for idx, moe, op in moes}
        except (ValueError, RuntimeError) as exc:
            raise VerifyGraphUnavailable("resident MoE graph setup failed") from exc
        maximum = self.buckets[-1]
        self.work = tuple(p.new_empty((maximum, *p.shape[2:])) for p in self.pools)
        self.work_rows = torch.arange(maximum, dtype=torch.int32, device=self.device)
        self.num_valid_sequences = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.kv_positions = {idx: pos for pos, idx in enumerate(metadata)}
        self.staging = (
            torch.empty((len(metadata), maximum, width, 1, first_kv["blocked_k"].shape[-1]),
                        dtype=first_kv["blocked_k"].dtype, device=self.device),
            torch.empty((len(metadata), maximum, width, 1, mla.indexer.index_head_dim),
                        dtype=torch.float8_e4m3fn, device=self.device),
            torch.empty((len(metadata), maximum, width), dtype=torch.float32, device=self.device),
        )
        # Keep the public MLA result contract as well as the offload fields.
        self.attention_staging = torch.empty((len(metadata), maximum, width, self.hidden_size),
                                              dtype=self.dtype, device=self.device)
        self.segment = KimiVerifyGraphSegment(self, context_factory)
        self.graphs = None
        self._capture_started = False
        self.storage_signature = self._storage_signature(metadata)
        self.allocated_bytes = 0
        self.cuda_reserved_bytes = 0
        # Allocate last so a failed tensor allocation cannot leak admission
        # capacity from a partially constructed runner. A pre-existing decode
        # scratch slot is borrowed, not owned by this runner.
        self._owns_scratch_slot = not manager.has_sequence_state_item(GRAPH_SCRATCH_SEQ_ID)
        self.scratch_slot = manager.allocate_state_item(GRAPH_SCRATCH_SEQ_ID)

    def _storage_signature(self, metadata):
        manager = self.owner.kda_state_manager
        pools = (manager.get_recurrent_tensors(), *manager.get_conv_tensors())
        return (tuple(tensor_signature(t) for t in (*pools, *manager.get_spec_checkpoint_workspace().tensors())),
                tuple((i, tensor_signature(m["blocked_k"]), tensor_signature(m["aux_blocked_k"]),
                       m["page_size_tokens"], m["aux_page_size"], m["max_seqlen"])
                      for i, m in metadata.items()))

    @torch.no_grad()
    def validate_fused_kda(self):
        """Resolve every KDA weight layout and AOT symbol before EP warmup."""
        from .serving_modules import _kda_project

        b = max(self.buckets)
        self.segment.setup_static_buffers(b)
        ctx = self.segment.contexts[b]
        hidden = torch.zeros((b * self.width, self.hidden_size), dtype=self.dtype, device=self.device)
        for layer in self.owner.model.model.layers:
            if not layer.is_linear_attn:
                continue
            attn = getattr(layer.self_attn, "module", layer.self_attn)
            _, _, _, g, beta, z, mixed = _kda_project(
                attn, hidden, decode=True, return_mixed_qkv=True)
            if mixed is None:
                raise VerifyGraphUnavailable(f"fused KDA projection missing at layer {layer.layer_idx}")
            physical = ctx.layer_rows[layer.layer_idx]
            ctx._fused_checkpoint_verify(attn, tuple(p[physical] for p in self.pools),
                                         physical, mixed, g, beta, z)

    def prepare_capture(self):
        """Allocate every local static bucket before startup EP consensus."""
        if self.graphs is not None:
            raise RuntimeError("verify graph capture is prepared once before readiness")
        self.pool.setup(log=False)
        for bucket in self.buckets:
            self.segment.setup_static_buffers(bucket)
        pinned = []
        for segment in self.moe_segments.values():
            # Preserve eager router arithmetic: slab fusion changes near-tie rounding.
            # Pin pre-fusion weight storages so a later decode-graph fusion in the
            # same process cannot free tensors captured inside these verify graphs.
            if hasattr(segment.resident.comm, "disabled"):
                segment.resident.comm.disabled = False
            gate = getattr(getattr(segment, "moe", None), "gate", None)
            if gate is not None and getattr(gate, "weight", None) is not None:
                pinned.append(gate.weight.detach())
            down_proj = getattr(getattr(segment, "resident", None), "down_proj", None)
            if down_proj is not None and getattr(down_proj, "weight", None) is not None:
                pinned.append(down_proj.weight.detach())
        self._pinned_weights = tuple(pinned)
        self.graphs = CUDAGraphManager(BatchSizeBucketing(list(self.buckets)), device=self.device)
        self.graphs._log_capture = False  # Defer logging until all ranks pass the budget check.
        self.graphs.WARMUP_ITERATIONS = self.graphs.WARMUP_ITERATIONS_SUBSEQUENT = 2
        self.graphs.register_segment("kimi_verify", self.segment)
        self.graphs.prepare_static_inputs("kimi_verify", self.buckets)
        self.allocated_bytes = self.static_bytes()
        if self.allocated_bytes + self.result_bytes >= GRAPH_MEMORY_LIMIT_BYTES:
            raise VerifyGraphUnavailable(
                f"verify static buffers and one result require "
                f"{self.allocated_bytes + self.result_bytes} bytes; limit is 4 GiB")

    def capture(self):
        """Run the collective phase; any exception here is fatal to startup."""
        if self.graphs is None:
            raise RuntimeError("prepare verify graph capture before startup consensus")
        if self._capture_started:
            raise RuntimeError("verify graphs are captured once before readiness")
        self._capture_started = True
        # Every EP rank captures the same ordered ladder; the shared graph pool
        # may reuse memory because only one verify transaction can be live.
        # Capture failure is fatal; process exit reclaims the capture state.
        with sparse_dispatch.defer_announcements():
            self.graphs.warmup_and_capture_buckets(list(reversed(self.buckets)))

    def check_capture_budget(self):
        """Check local overhead after collective capture returned successfully."""
        self.allocated_bytes = self.static_bytes()
        self.cuda_reserved_bytes = max(0, torch.cuda.memory_reserved(self.device) - self.reserved_before)
        if max(self.allocated_bytes, self.cuda_reserved_bytes) + self.result_bytes >= GRAPH_MEMORY_LIMIT_BYTES:
            raise VerifyGraphUnavailable(
                f"verify graph overhead exceeds 4 GiB: static={self.allocated_bytes} bytes, "
                f"additional CUDA reserved={self.cuda_reserved_bytes} bytes, "
                f"one result={self.result_bytes} bytes")

    def log_capture_summary(self) -> None:
        sparse_dispatch.flush_deferred_announcements()
        allocated, reserved, result = self.allocated_bytes, self.cuda_reserved_bytes, self.result_bytes
        eventlog_process.emit_or_defer_startup_log(self.pool.log_allocation)
        eventlog_process.emit_or_defer_startup_log(lambda: logger.info(
            "Kimi verify graph memory: static=%d bytes (%.2f MiB); additional CUDA reserved=%d bytes "
            "(%.3f GiB); one result=%d bytes; pre-reserved checkpoints excluded",
            allocated, allocated / 2**20, reserved, reserved / 2**30, result,
        ))

    def release(self):
        """Drop a refused startup capture without retaining its static storage."""
        sparse_dispatch.discard_deferred_announcements()
        if self.graphs is not None:
            for bucket in self.buckets:
                self.graphs.drop_bucket(bucket)
        self.graphs = None
        self.pool.release()
        self.segment.contexts.clear()
        self.segment.banks.clear()
        self.segment.maps.clear()
        self.segment.captures.clear()
        self.work = self.staging = ()
        self.attention_staging = None
        self._pinned_weights = ()
        if self._owns_scratch_slot:
            self.owner.kda_state_manager.release_sequence_states([GRAPH_SCRATCH_SEQ_ID])
            self._owns_scratch_slot = False

    def static_bytes(self):
        tensors = [*self.pool._base.values(), *self.work, *self.staging,
                   self.attention_staging, self.work_rows, self.num_valid_sequences,
                   *self.segment.banks.values()]
        for bufs in self.pool._views.values():
            if is_dataclass(bufs):
                tensors.extend(t for f in fields(bufs) if isinstance((t := getattr(bufs, f.name)), torch.Tensor))
        for b, ctx in self.segment.contexts.items():
            tensors.extend((ctx.slots, ctx._work_slots, ctx.valid_token_widths))
            tensors.extend(self.segment.captures[b].values())
            bucket_map = self.segment.maps[b]
            if is_dataclass(bucket_map):
                tensors.extend(
                    t for f in fields(bucket_map) if isinstance((t := getattr(bucket_map, f.name)), torch.Tensor)
                )
            for row in ctx.mla_inputs.values():
                tensors.extend(row[k] for k in ("start_positions", "valid_token_widths", "page_table", "aux_page_table"))
        if self.graphs is not None:
            for inputs in self.graphs._static_inputs["kimi_verify"].values():
                tensors.extend(inputs.values())
        return sum({storage_id(t): t.untyped_storage().nbytes() for t in tensors}.values())

    def bucket_for_step(self, batch, active_width=None):
        w_active = self.width if active_width is None else active_width
        max_group_rows = synchronized_verify_rows(self.owner.model, w_active)
        return verify_bucket(batch, self.width, self.tp_size,
                             ResidentEPMXFP4MoELayer.num_tokens_per_rank, self.buckets,
                             active_width=active_width, max_group_rows=max_group_rows)[0]

    def replay(self, context, *, input_ids, inputs_embeds, capture_spec, capture_buffers):
        # A captured graph is a startup-wide decision. Every replay violation
        # is fatal; no rank may switch to eager while peers replay collectives.
        if self.graphs is None:
            raise VerifyGraphUnavailable("verify graphs were not captured before readiness")
        if not 1 <= context.width <= self.width:
            raise VerifyGraphUnavailable(f"verify width {context.width} exceeds captured width {self.width}")
        if capture_spec != self.capture_spec:
            raise VerifyGraphUnavailable("hidden capture specification differs from startup capture")
        bucket = self.bucket_for_step(context.batch, active_width=context.width)
        if self._storage_signature(context.mla_inputs) != self.storage_signature:
            raise RuntimeError("verify graph KV/KDA storage or geometry changed after startup capture")
        for idx, inputs in context.mla_inputs.items():
            for key in ("page_table", "aux_page_table"):
                if inputs[key].shape[1] > self.metadata[idx][key].shape[1]:
                    raise VerifyGraphUnavailable(f"layer {idx} {key} exceeds captured capacity")
            if inputs.get("kv_writer") is not None and inputs.get("writer_capture") is None:
                raise VerifyGraphUnavailable(f"layer {idx} KV writer has no capture-only callback")
        if capture_buffers is not None and set(capture_buffers) != set(capture_spec.target_layer_ids):
            raise ValueError("capture_buffers must cover exactly capture_layer_indices")
        w = context.width
        hidden_input = self.owner.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        validate_capture_buffers(capture_buffers, hidden_input, None)
        if w < self.width:
            hidden_input = torch.nn.functional.pad(hidden_input, (0, 0, 0, self.width - w))
        self.segment.prepare(bucket, context)
        # Use the globally chosen bucket rather than the local batch in the
        # generic manager. It copies and zeros the local input tail itself.
        outputs = self.graphs.replay("kimi_verify", batch_size=bucket, inputs_embeds=hidden_input)
        context.workspace = self.segment.contexts[bucket].workspace
        b = context.batch
        hidden = outputs["hidden_states"][:b, :w].clone()
        validate_capture_buffers(capture_buffers, hidden, self.segment.banks[bucket])
        captures = CapturedHiddenStates(capture_spec=capture_spec)
        for idx in capture_spec.target_layer_ids:
            value = outputs[f"hidden_layer_{idx}"][:b, :w]
            if capture_buffers is not None:
                capture_buffers[idx].copy_(value)
                value = capture_buffers[idx]
            else:
                value = value.clone()
            captures[idx] = value
        # Offload callbacks retain these rows until asynchronous retirement.
        # Clone each compact stack once, just as whole-model decode does; a
        # later replay must not overwrite a pending step's Host KV sources.
        staged = tuple(t[:, :b, :w].clone() for t in self.staging)
        attention = self.attention_staging[:, :b, :w].clone()
        for idx, pos in self.kv_positions.items():
            k, index, scales = (t[pos] for t in staged)
            context.mla_outputs[idx] = KimiDsaGraphStep(attention[pos], k, index, scales)
            capture = context.mla_inputs[idx].get("writer_capture")
            if capture is not None:
                capture(idx, k)
                capture(idx, index, scales=scales, auxiliary=True)
        return hidden, captures
