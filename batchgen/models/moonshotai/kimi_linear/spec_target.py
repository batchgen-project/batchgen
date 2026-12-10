"""Kimi target-model seam: causal multi-token verify, then explicit KDA commit.

The scheduler owns speculative paged-KV capacity and accepted cache lengths.
This seam owns one outstanding KDA transaction. Verification uses the ordinary
decoder/Block AttnRes body with a per-call attention operator, so it never
invokes the single-token wrapper that mutates live recurrent state.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache, partial

import torch

from batchgen.contracts.spec_algorithm import DraftParallelLayout

from .kda_spec_verify import (
    KDAVerifyInputs,
    kda_advance_accepted_only,
    kda_verify_step_readonly,
    kda_verify_step_with_checkpoints,
)
from .layer_body import validate_hidden_capture
from .spec_kda_validation import FusedVerifyValidation, bind_fused_verify_decode

MODULE_CONTRACT = {
    "purpose": "Compose Kimi speculative KDA and paged DSA verification behind the model seam.",
    "state_lifetime": "phase",
    "owned_mutable_state": ("KimiSpecTargetInterface._pending",),
    "allowed_collaborators": (
        "batchgen.contracts.spec_algorithm",
        "batchgen.models.moonshotai.kimi_linear.layer_body",
        "batchgen.models.moonshotai.kimi_linear.spec_kda_validation",
        "batchgen.models.moonshotai.kimi_linear.verify_cuda_graph",
        "batchgen.models.moonshotai.kimi_linear.kda_spec_verify",
        "batchgen.models.moonshotai.kimi_linear.dsa_decode",
        "batchgen.models.moonshotai.kimi_linear.serving_modules",
        "batchgen_kernels.attention.kda_fused_decode",
    ),
}


logger = logging.getLogger(__name__)


def _safe_exc_type_name(exc: BaseException) -> str:
    # Read built-in __name__ only on plain type subclasses, never invoking a custom metaclass.
    exc_type = type(exc)
    if type(exc_type) is not type:
        return "Exception"
    name = exc_type.__name__
    return name if type(name) is str and name.isascii() else "Exception"


def _safe_format_exc(exc: BaseException) -> str:
    name = _safe_exc_type_name(exc)
    try:
        return f"{name}: {exc}"
    except Exception:
        return f"{name}: <unformattable>"


def _safe_log_exception(msg: str, *args) -> None:
    try:
        logger.exception(msg, *args)
    except Exception:
        # A handler failure must not replace the startup error or interrupt cleanup.
        pass


def _cleanup_failed_verify_graph(graph, reason: str, *, empty_cache: bool) -> str:
    """Preserve the startup refusal even if either cleanup operation fails."""
    errors = []
    if graph is not None:
        try:
            graph.release()
        except Exception as exc:
            _safe_log_exception("Failed to release Kimi verify graph after %s", reason)
            errors.append(f"graph.release() {_safe_format_exc(exc)}")
    if empty_cache:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            _safe_log_exception("Failed to clear CUDA cache after %s", reason)
            errors.append(f"CUDA cache cleanup {_safe_format_exc(exc)}")
    if errors:
        return f"{reason}; cleanup errors: {'; '.join(errors)}"
    return reason


@lru_cache(maxsize=32)
def _warn_fused_verify_gap(reason):
    logger.warning("Kimi fused KDA verify unavailable; using checkpoint tensor path: %s", reason)


@dataclass
class KimiSpecVerifyResult:
    hidden_states: torch.Tensor
    logits: torch.Tensor
    captured_hidden_states: dict[int, torch.Tensor]
    mla_outputs: dict
    tier: str
    _context: object = field(repr=False)

    def commit(self, accepted_counts: torch.Tensor) -> None:
        """Publish KDA state only; the scheduler publishes the same KV lengths."""
        self._context.commit(accepted_counts)

    def abort(self) -> None:
        """Drop the transaction without touching any live KDA state."""
        self._context.close()


class _VerifyContext:
    def __init__(self, owner, manager, slots, batch, width, tier, mla_inputs, mla_fn, valid_token_widths=None, *, lease=True):
        self.owner = owner
        self.manager = manager
        # The runtime may refresh its static slot buffer after verify. Retain
        # this transaction's mapping so commit cannot target another sequence.
        self.slots = slots.clone()
        self.batch = batch
        self.width = width
        self.valid_token_widths = valid_token_widths
        self.tier = tier
        self.mla_inputs = mla_inputs
        self.mla_fn = mla_fn
        self.mla_outputs = {}
        self.saved_inputs = [None] * manager.config.num_kda_layers
        self.closed = False
        self.layer_rows = {}
        self._fused_work = None
        self._fused_pool_geometry = None
        self._work_slots = None
        self._clamped_slots = None
        self._fused_import_error = None
        for layer in owner.model.model.layers:
            if layer.is_linear_attn:
                physical = (manager.resolve_physical_layer(layer.layer_idx)
                            if manager.uses_logical_layer_mapping else len(self.layer_rows))
                self.layer_rows[layer.layer_idx] = physical
            elif layer.layer_idx not in mla_inputs:
                raise ValueError(f"missing MLA verify metadata for layer {layer.layer_idx}")
        if sorted(self.layer_rows.values()) != list(range(manager.config.num_kda_layers)):
            raise ValueError("model KDA layers must cover the manager's physical rows exactly")
        self.workspace = None
        self._validation = None
        if tier == "checkpoint":
            self.workspace = manager.get_spec_checkpoint_workspace().for_verify(batch, width)
            self._validation = FusedVerifyValidation(
                self.workspace, (manager.get_recurrent_tensors(), *manager.get_conv_tensors()),
                batch, width)
        self.require_fused = False
        if lease:
            manager.begin_speculative_verify(self)

    def _fused_unavailable(self, reason, *, cause=None):
        if self.require_fused:
            from .verify_cuda_graph import VerifyGraphUnavailable
            raise VerifyGraphUnavailable(f"fused KDA {reason}") from cause
        detail = f"{reason}: {_safe_format_exc(cause)}" if cause is not None else reason
        _warn_fused_verify_gap(detail)

    def _fused_checkpoint_verify(self, attn, pools, physical, mixed_qkv, g, beta, z):
        """Run AOT token steps on transaction-owned scratch, never live pools."""
        from .serving_modules import _kda_fused_conv_args, _kda_o_norm_eps

        if self._fused_import_error is not None:
            reason, cause = self._fused_import_error
            self._fused_unavailable(reason, cause=cause)
            return None
        try:
            from batchgen_kernels.attention.kda_fused_decode import coverage_gap
        except ImportError as exc:
            reason = "kda_fused_decode import failed"
            self._fused_import_error = (reason, exc)
            self._fused_unavailable(reason, cause=exc)
            return None
        conv_args = tuple(_kda_fused_conv_args(conv)
                          for conv in (attn.q_conv1d, attn.k_conv1d, attn.v_conv1d))
        if any(args is None for args in conv_args):
            missing = ", ".join(name for name, args in zip(
                ("q_conv1d", "k_conv1d", "v_conv1d"), conv_args) if args is None)
            self._fused_unavailable(f"{missing} weight/bias not in native fp32 [channels, 4] layout")
            return None
        (wq, bq), (wk, bk), (wv, bv) = conv_args
        batch, width = self.batch, self.width
        heads, dim = attn.num_heads, attn.head_dim
        geometry = tuple((p.shape, p.dtype, p.device) for p in pools)
        if self._fused_work is None:
            if (self.slots.shape != (batch,) or self.slots.dtype not in (torch.int32, torch.int64)
                    or self.slots.device != pools[0].device):
                raise ValueError("slot_indices must be [batch] integers on the state device")
            torch._assert_async(
                ((self.slots >= -1) & (self.slots < pools[0].shape[0])).all(),
                "verify state slot out of range (-1 is padding)",
            )
            self._fused_work = tuple(p.new_empty((batch, *p.shape[1:])) for p in pools)
            self._fused_pool_geometry = geometry
            self._work_slots = torch.where(
                self.slots >= 0, torch.arange(batch, dtype=torch.int32, device=self.slots.device), -1)
            self._clamped_slots = self.slots.to(torch.long).clamp(min=0)
            self._validation.check_sources(self._fused_work)
        elif geometry != self._fused_pool_geometry:
            raise ValueError("KDA layers must share speculative working-state geometry")
        work_rec, work_cq, work_ck, work_cv = self._fused_work
        # Materialize four step-major slabs once; each token view is contiguous.
        mixed_qkv_wb = mixed_qkv.view(batch, width, 3 * heads * dim).transpose(0, 1).contiguous()
        f_wb = g.view(batch, width, heads * dim).transpose(0, 1).contiguous()
        beta_wb = beta.view(batch, width, heads).transpose(0, 1).contiguous()
        z_wb = z.view(batch, width, heads * dim).transpose(0, 1).contiguous()
        self._validation.check_sources((mixed_qkv, g, beta, z))
        gap = self._validation.coverage_gap(coverage_gap, (
            mixed_qkv_wb[0], f_wb[0], beta_wb[0], work_cq, work_ck, work_cv,
            wq, wk, wv, bq, bk, bv, attn.A_log, attn.dt_bias, z_wb[0], attn.o_norm.weight,
            work_rec, self._work_slots,
        ))
        if gap is not None:
            self._fused_unavailable(gap)
            return None
        if self.owner._fused_verify_decode is None:
            try:
                self.owner._fused_verify_decode = bind_fused_verify_decode()
            except (ImportError, AttributeError) as exc:
                reason = "kda_fused_decode extension bind failed"
                self._fused_import_error = (reason, exc)
                self._fused_unavailable(reason, cause=exc)
                return None
        checkpoints = self.workspace.layer(physical)
        for pool, work in zip(pools, self._fused_work):
            torch.index_select(pool, 0, self._clamped_slots, out=work)
        out = torch.empty((batch, width, heads * dim), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
        onorm_eps = _kda_o_norm_eps(attn)
        for step in range(width):
            try:
                value = self.owner._fused_verify_decode(
                    mixed_qkv_wb[step], f_wb[step],
                    beta_wb[step], work_cq, work_ck, work_cv,
                    wq, wk, wv, bq, bk, bv, attn.A_log, attn.dt_bias,
                    z_wb[step], attn.o_norm.weight, work_rec, self._work_slots,
                    scale=dim ** -0.5, onorm_eps=onorm_eps, lower_bound=attn.gate_lower_bound,
                )
            except (ImportError, AttributeError) as exc:
                # The Python wrapper loads the AOT image lazily on its first
                # call. Live pools are still pristine, so fallback is safe.
                reason = "kda_fused_decode extension call failed"
                self._fused_import_error = (reason, exc)
                self._fused_unavailable(reason, cause=exc)
                return None
            out[:, step].copy_(value)
            for checkpoint, work in zip(checkpoints, self._fused_work):
                checkpoint[:batch, step].copy_(work)
        # The AOT output already includes gated RMSNorm.
        return out.view(batch * width, heads, dim)

    def attention(self, layer, hidden_states):
        from .serving_modules import _kda_project, _reduce_mla_tp_output

        # Serving wraps attention handles; standalone CPU models use the same
        # module directly. This unwraps weights, never calls the stateful wrapper.
        attn = getattr(layer.self_attn, "module", layer.self_attn)
        if not layer.is_linear_attn:
            step = self.mla_fn(
                attn, hidden_states, layer_idx=layer.layer_idx,
                **{key: value for key, value in self.mla_inputs[layer.layer_idx].items()
                   if key != "writer_capture"},
            )
            self.mla_outputs[layer.layer_idx] = step
            return step.attn_output
        batch, width, hidden = hidden_states.shape
        if batch == 0 and self.tier == "checkpoint":
            return hidden_states.new_empty((0, width, hidden))
        q, k, v, g, beta, z, mixed_qkv = _kda_project(
            attn, hidden_states.reshape(batch * width, hidden), decode=True, return_mixed_qkv=True)
        heads, dim = attn.num_heads, attn.head_dim
        physical = self.layer_rows[layer.layer_idx]
        # Physical-row views avoid interpreting dense pool rows as logical
        # model-layer ids when the manager has an explicit layer map.
        pools = (self.manager.get_recurrent_tensors()[physical],
                 *(pool[physical] for pool in self.manager.get_conv_tensors()))
        out = None
        if (self.tier == "checkpoint" and mixed_qkv is not None
                and (hidden_states.is_cuda or self.require_fused)
                and bool(getattr(attn, "use_full_rank_gate", False))):
            out = self._fused_checkpoint_verify(attn, pools, physical, mixed_qkv, g, beta, z)
        if out is None and self.require_fused:
            self._fused_unavailable(f"mixed projection or full-rank gate missing at layer {layer.layer_idx}")
        if out is None:
            out = self._tensor_verify(attn, pools, physical, q, k, v, g, beta, z)
        if self.valid_token_widths is not None:
            live = (self.valid_token_widths > 0).repeat_interleave(width)
            out = torch.where(live[:, None, None], out, 0)
        out = attn.o_proj(out.reshape(batch * width, heads * dim))
        return _reduce_mla_tp_output(attn, out).reshape(batch, width, hidden)

    def _tensor_verify(self, attn, pools, physical, q, k, v, g, beta, z):
        from .serving_modules import _conv_weights

        batch, width = self.batch, self.width
        heads, dim = attn.num_heads, attn.head_dim
        weights = tuple(_conv_weights(conv, q.dtype)
                        for conv in (attn.q_conv1d, attn.k_conv1d, attn.v_conv1d))
        inputs = KDAVerifyInputs(
            *(t.reshape(batch, width, heads, dim) for t in (q, k, v, g)),
            beta.reshape(batch, width, heads), attn.A_log, attn.dt_bias,
            tuple(pair[0] for pair in weights), tuple(pair[1] for pair in weights),
            lower_bound=attn.gate_lower_bound,
        )
        if self.tier == "checkpoint":
            out = kda_verify_step_with_checkpoints(
                *pools, self.slots, inputs, *self.workspace.layer(physical)
            )
        else:
            out, saved = kda_verify_step_readonly(*pools, self.slots, inputs)
            self.saved_inputs[physical] = saved
        return attn.o_norm(out.reshape(batch * width, heads, dim), z)

    def commit(self, accepted_counts):
        if self.closed:
            raise RuntimeError("speculative transaction is already closed")
        self.manager.require_speculative_verify_owner(self)
        if self.tier == "checkpoint":
            self.manager.commit_from_checkpoints(
                self.slots, accepted_counts,
                *(t[:, :self.batch, :self.width] for t in self.workspace.tensors()),
            )
        else:
            self.manager.commit_readonly_advance(
                self.slots, accepted_counts, self.saved_inputs, kda_advance_accepted_only
            )
        self.close()

    def ffn(self, layer, hidden_states):
        return self.owner._ffn_ops[layer.layer_idx](hidden_states)

    def close(self):
        if self.closed:
            raise RuntimeError("speculative transaction is already closed")
        self.manager.end_speculative_verify(self)
        self.closed = True
        self.saved_inputs = []
        self.workspace = None
        self._fused_work = None
        self._work_slots = None
        self._clamped_slots = None
        self.owner._pending = None


class KimiSpecTargetInterface:
    """Callable vocabulary modules and one verify/commit transaction at a time.

    Resolve/reuse this interface for a model phase. Checkpoint capacity is
    allocated by the caller at setup; this interface never allocates it on
    verify or silently switches tiers when a workspace is absent.
    """

    has_linear_attention_state = True
    supports_kda_spec_rollback = True
    capture_mode = "post_layer_partial_sum"

    def __init__(self, model, *, kda_state_manager=None):
        self.model = model
        self._bound_manager = kda_state_manager
        self._pending = None
        self._ffn_ops = self._bind_ffn_ops()
        self.checkpoint_budget_bytes = 0
        self.verify_graph = None
        self._fused_verify_decode = None
        self._graph_unavailable_reason = "verify graph was not prepared before readiness"
        self._graph_prepare_attempted = False

    def reserve_speculative_state(self, *, max_batch, max_verify_width,
                                  checkpoint_budget_bytes):
        """Reserve and report exact checkpoint bytes before the KV pool is sized."""
        manager = self.kda_state_manager
        # Validate through the storage contract, including an explicit zero
        # budget (readonly verification followed by accepted-prefix replay).
        manager.select_speculative_kda_tier(
            max_batch, max_verify_width, checkpoint_budget_bytes=checkpoint_budget_bytes
        )
        state_bytes = manager.per_sequence_state_bytes()
        tokens = min(max_batch * max_verify_width, checkpoint_budget_bytes // state_bytes)
        if checkpoint_budget_bytes and not tokens:
            raise ValueError("KDA checkpoint budget cannot hold one token's state")
        if self._pending is not None:
            raise RuntimeError("cannot reserve checkpoint storage during verification")
        workspace = manager.allocate_spec_checkpoint_workspace(tokens, 1)
        if workspace.allocated_bytes != tokens * state_bytes:
            raise RuntimeError("KDA checkpoint allocation disagrees with its exact byte budget")
        self.checkpoint_budget_bytes = workspace.allocated_bytes
        return workspace.allocated_bytes

    @torch.no_grad()
    def prewarm_verify_graphs(self, *, primary, auxiliary, width, max_batch, max_seqlen,
                             capture_spec, buckets=None) -> bool:
        """Called by startup after real paged storage is bound, before readiness."""
        from .verify_cuda_graph import (
            KimiVerifyGraphRunner,
            VerifyGraphUnavailable,
            prepare_startup_consensus_group,
            startup_graph_consensus,
        )

        if self._graph_prepare_attempted:
            return bool(self.has_captured_verify_graphs)
        self._graph_prepare_attempted = True
        manager = self.kda_state_manager
        if manager.device.type != "cuda" or self.checkpoint_budget_bytes == 0:
            return False
        consensus_group = prepare_startup_consensus_group(manager.device)
        graph, reason = None, None
        local_exc: Exception | None = None
        try:
            if auxiliary is None:
                raise VerifyGraphUnavailable("DSA auxiliary KV manager is missing")
            capacity = manager.get_spec_checkpoint_workspace().capacity_tokens // width
            upper = min(max_batch, capacity)
            if buckets is None:
                # Keep padding within the exact checkpoint/admission limit,
                # including non-power-of-two maxima and batches above 32.
                buckets = tuple(1 << i for i in range(upper.bit_length())) if upper > 0 else ()
                if upper > 0 and buckets[-1] != upper:
                    buckets += (upper,)
            available = tuple(b for b in buckets if b <= upper)
            if not available:
                raise VerifyGraphUnavailable("checkpoint budget cannot hold a verify graph bucket")
            metadata = {}
            starts = torch.zeros(1, dtype=torch.int32, device=manager.device)
            for layer in self.model.model.layers:
                if layer.is_linear_attn:
                    continue
                idx = layer.layer_idx
                k, _ = primary.get_layer_kv_cache(idx)
                aux, _ = auxiliary.get_layer_kv_cache(idx)
                table = primary.get_cuda_graph_page_table_storage()
                atable = auxiliary.get_cuda_graph_page_table_storage()
                metadata[idx] = dict(
                    start_positions=starts, valid_token_widths=starts,
                    num_valid_sequences=starts, page_table=table, aux_page_table=atable,
                    blocked_k=k, aux_blocked_k=aux,
                    page_size_tokens=primary.config.page_size_tokens,
                    aux_page_size=auxiliary.config.page_size_tokens, max_seqlen=max_seqlen)
            graph = KimiVerifyGraphRunner(self, width=width, buckets=available,
                                         metadata=metadata, capture_spec=capture_spec,
                                         context_factory=_VerifyContext)
            graph.prepare_capture()
            graph.validate_fused_kda()
        except Exception as exc:
            local_exc = exc
            reason = f"verify graph preflight failed ({_safe_exc_type_name(exc)})"
        reason = startup_graph_consensus(
            reason, manager.device, buckets=available if reason is None else None,
            group=consensus_group,
        )
        if reason is None:
            try:
                graph.capture()
            except Exception:
                # A peer may still be inside EP warmup. Reusing that communicator
                # for refusal consensus can deadlock; let the worker pool fail.
                _safe_log_exception("Fatal distributed Kimi verify graph capture failure; aborting startup")
                try:
                    graph.release()
                except Exception:
                    _safe_log_exception("Failed to release Kimi verify graph after fatal capture failure")
                raise
            try:
                graph.check_capture_budget()
            except Exception as exc:
                local_exc = exc
                reason = f"verify graph post-capture budget failed ({_safe_exc_type_name(exc)})"
            reason = startup_graph_consensus(reason, manager.device, group=consensus_group)
        if reason is not None:
            detail = reason
            if local_exc is not None:
                detail += f"; local detail: {_safe_format_exc(local_exc)}"
                if local_exc.__cause__ is not None:
                    detail += f"; cause: {_safe_format_exc(local_exc.__cause__)}"
            detail = _cleanup_failed_verify_graph(
                graph, detail, empty_cache=(local_exc is not None or graph is not None),
            )
            self._graph_unavailable_reason = detail
            if local_exc is not None:
                raise RuntimeError(f"Kimi verify CUDA graph prewarm failed: {detail}") from local_exc
            raise RuntimeError(f"Kimi verify CUDA graph prewarm failed: {detail}")
        graph.log_capture_summary()
        self.verify_graph = graph
        return True

    @property
    def has_captured_verify_graphs(self) -> bool:
        return self.verify_graph is not None and self.verify_graph.graphs is not None

    def release_verify_graphs(self) -> None:
        if self.verify_graph is not None:
            self.verify_graph.release()
            self.verify_graph = None
        self._graph_prepare_attempted = False
        self._graph_unavailable_reason = None

    def _bind_ffn_ops(self):
        """Setup-time binding: refuse unconfigured/streamed MoE before verify.

        Calling the generic MoE forward would permit the eager or streamed
        expert-count host readback. Bind the existing resident decode operator
        directly; all tensor math and collectives remain owned by that operator.
        """
        from .serving_modules import moe_forward_resident_ep_decode

        operators = {}
        for layer in self.model.model.layers:
            moe = getattr(layer, "block_sparse_moe", None)
            if moe is None:
                operators[layer.layer_idx] = layer._run_ffn
                continue
            resident = getattr(moe, "_resident_ep_moe", None)
            if resident is None:
                raise RuntimeError(
                    f"speculative verify requires resident decode MoE at layer {layer.layer_idx}"
                )
            operators[layer.layer_idx] = partial(
                moe_forward_resident_ep_decode, moe, resident=resident
            )
        return operators

    @property
    def draft_parallel_layout(self):
        # The serving strategy installs these coordinates from its planned
        # attention layout. Standalone nn.Embedding/Linear models are TP1.
        layer = self.model.model.layers[0]
        attn = getattr(layer.self_attn, "module", layer.self_attn)
        if isinstance(self.model.model.embed_tokens, torch.nn.Embedding) and isinstance(self.model.lm_head, torch.nn.Linear):
            return DraftParallelLayout(1, 0)
        if not all(hasattr(attn, name) for name in ("attn_tp_size", "attn_tp_rank", "attn_tp_group")):
            raise ValueError("target has no declared draft-compatible TP layout")
        layout = DraftParallelLayout(attn.attn_tp_size, attn.attn_tp_rank)
        if layout.tp_size > 1 and attn.attn_tp_group is None:
            raise ValueError("target TP layout has no process group")
        if (self.model.model.embed_tokens.tp_group is not attn.attn_tp_group
                or self.model.lm_head.tp_group is not attn.attn_tp_group
                or self.model.lm_head.tp_size != layout.tp_size):
            raise ValueError("target vocabulary and draft TP layouts disagree")
        return layout

    def draft_all_reduce(self, tensor):
        layer = self.model.model.layers[0]
        attn = getattr(layer.self_attn, "module", layer.self_attn)
        torch.distributed.all_reduce(tensor, group=attn.attn_tp_group)
        return tensor

    @property
    def embed_tokens(self):
        return self.model.model.embed_tokens

    def lm_head(self, hidden):
        shape = hidden.shape[:-1]
        logits = self.model.lm_head(hidden.reshape(-1, 1, hidden.shape[-1]))
        return logits.reshape(*shape, logits.shape[-1])

    @property
    def kda_state_manager(self):
        if self._bound_manager is not None:
            return self._bound_manager
        managers = [getattr(layer.self_attn, "state_manager", None)
                    for layer in self.model.model.layers if layer.is_linear_attn]
        if not managers or managers[0] is None or any(m is not managers[0] for m in managers):
            raise RuntimeError("bind one initialized KDA state manager before speculative verify")
        return managers[0]

    @torch.no_grad()
    def verify_multi_token(
        self, *, slot_indices: torch.Tensor, checkpoint_budget_bytes: int,
        mla_verify_inputs: dict, input_ids=None, inputs_embeds=None,
        capture_layer_indices: tuple[int, ...] = (), capture_buffers=None,
        mla_verify_fn=None, valid_token_widths=None, capture_spec=None,
    ) -> KimiSpecVerifyResult:
        """Verify [B,S] token ids or [B,S,H] embeddings without changing live KDA.

        MLA metadata is keyed by logical layer; each entry is passed to
        dsa_verify_multi_token. An explicitly supplied operator may implement
        the same contract for CPU testing. The default is the production DSA
        orchestration, not an eager attention fallback. All S logits are kept,
        even when the serving lm_head has its last-token pre-hook installed.
        """
        if self._pending is not None:
            raise RuntimeError("commit or abort the outstanding verify before reusing its workspace")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("provide exactly one of input_ids and inputs_embeds")
        shape = input_ids.shape if inputs_embeds is None else inputs_embeds.shape
        if len(shape) != (2 if inputs_embeds is None else 3) or shape[1] < 1:
            raise ValueError("verify requires [batch, positive width] tokens")
        batch, width = shape[:2]
        if slot_indices.shape != (batch,):
            raise ValueError("slot_indices must contain one entry per sequence")
        capture_spec = validate_hidden_capture(len(self.model.model.layers), capture_layer_indices,
                                               capture_spec=capture_spec)
        capture_layer_indices = capture_spec.target_layer_ids
        manager = self.kda_state_manager
        from .verify_cuda_graph import VerifyGraphUnavailable, synchronized_verify_rows

        global_rows = synchronized_verify_rows(self.model, width)
        if global_rows is None:
            global_rows = batch
        if batch > global_rows:
            raise ValueError("local verify batch exceeds synchronized EP row bound")
        tier = manager.select_speculative_kda_tier(
            global_rows, width, checkpoint_budget_bytes=checkpoint_budget_bytes
        )
        graph_buckets = getattr(self.verify_graph, "buckets", ())
        if graph_buckets and global_rows > max(graph_buckets):
            # Narrow transactions can fit checkpoint bytes but exceed the
            # fixed-width captured ladder. All DP ranks must choose eager.
            tier = "readonly_recompute"
        use_graph = (tier == "checkpoint" and mla_verify_fn is None
                     and (input_ids if inputs_embeds is None else inputs_embeds).is_cuda)
        if mla_verify_fn is None:
            from .dsa_decode import dsa_verify_multi_token

            mla_verify_fn = dsa_verify_multi_token
        context = _VerifyContext(
            self, manager, slot_indices, batch, width, tier, mla_verify_inputs, mla_verify_fn, valid_token_widths
        )
        self._pending = context
        try:
            graph_output = None
            if use_graph:
                if self.verify_graph is None:
                    raise VerifyGraphUnavailable(
                        self._graph_unavailable_reason
                        or "Kimi verify CUDA graphs were not prewarmed before checkpoint verify"
                    )
                graph_output = self.verify_graph.replay(
                    context, input_ids=input_ids, inputs_embeds=inputs_embeds,
                    capture_spec=capture_spec, capture_buffers=capture_buffers)
            if graph_output is None:
                output = self.model.model(
                    input_ids=input_ids, inputs_embeds=inputs_embeds,
                    capture_layer_indices=capture_layer_indices,
                    capture_buffers=capture_buffers, capture_spec=capture_spec, spec_verify_context=context,
                )
                hidden, captures = output if capture_layer_indices else (output, {})
            else:
                hidden, captures = graph_output
            # Keep the callable module and its TP collectives/hooks. A one-token
            # row per query prevents the serving last-token hook dropping S-1.
            logits = self.lm_head(hidden.reshape(batch * width, 1, hidden.shape[-1]))
            logits = logits.reshape(batch, width, logits.shape[-1])
            return KimiSpecVerifyResult(hidden, logits, captures, context.mla_outputs, tier, context)
        except Exception:
            if self.model.model.use_attn_residuals:
                self.model.model._release_block_residual()
            context.close()
            raise
