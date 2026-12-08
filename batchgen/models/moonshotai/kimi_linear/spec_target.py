"""Kimi target-model seam: causal multi-token verify, then explicit KDA commit.

The scheduler owns speculative paged-KV capacity and accepted cache lengths.
This seam owns one outstanding KDA transaction. Verification uses the ordinary
decoder/Block AttnRes body with a per-call attention operator, so it never
invokes the single-token wrapper that mutates live recurrent state.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import torch

from batchgen.contracts.spec_algorithm import DraftParallelLayout
from .layer_body import validate_hidden_capture
from .kda_spec_verify import (
    KDAVerifyInputs,
    kda_advance_accepted_only,
    kda_verify_step_readonly,
    kda_verify_step_with_checkpoints,
)

MODULE_CONTRACT = {
    "purpose": "Compose Kimi speculative KDA and paged DSA verification behind the model seam.",
    "state_lifetime": "phase",
    "owned_mutable_state": ("KimiSpecTargetInterface._pending",),
    "allowed_collaborators": (
        "batchgen.contracts.spec_algorithm",
        "batchgen.models.moonshotai.kimi_linear.layer_body",
        "batchgen.models.moonshotai.kimi_linear.kda_spec_verify",
        "batchgen.models.moonshotai.kimi_linear.dsa_decode",
        "batchgen.models.moonshotai.kimi_linear.serving_modules",
    ),
}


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
    def __init__(self, owner, manager, slots, batch, width, tier, mla_inputs, mla_fn, valid_token_widths=None):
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
        if tier == "checkpoint":
            self.workspace = manager.get_spec_checkpoint_workspace().for_verify(batch, width)
        manager.begin_speculative_verify(self)

    def attention(self, layer, hidden_states):
        from .serving_modules import _conv_weights, _kda_project, _reduce_mla_tp_output

        # Serving wraps attention handles; standalone CPU models use the same
        # module directly. This unwraps weights, never calls the stateful wrapper.
        attn = getattr(layer.self_attn, "module", layer.self_attn)
        if not layer.is_linear_attn:
            step = self.mla_fn(
                attn, hidden_states, layer_idx=layer.layer_idx,
                **self.mla_inputs[layer.layer_idx],
            )
            self.mla_outputs[layer.layer_idx] = step
            return step.attn_output
        batch, width, hidden = hidden_states.shape
        q, k, v, g, beta, z = _kda_project(attn, hidden_states.reshape(batch * width, hidden), decode=True)
        heads, dim = attn.num_heads, attn.head_dim
        weights = tuple(_conv_weights(conv, q.dtype)
                        for conv in (attn.q_conv1d, attn.k_conv1d, attn.v_conv1d))
        inputs = KDAVerifyInputs(
            *(t.reshape(batch, width, heads, dim) for t in (q, k, v, g)),
            beta.reshape(batch, width, heads), attn.A_log, attn.dt_bias,
            tuple(pair[0] for pair in weights), tuple(pair[1] for pair in weights),
            lower_bound=attn.gate_lower_bound,
        )
        physical = self.layer_rows[layer.layer_idx]
        # Physical-row views avoid interpreting dense pool rows as logical
        # model-layer ids when the manager has an explicit layer map.
        pools = (self.manager.get_recurrent_tensors()[physical],
                 *(pool[physical] for pool in self.manager.get_conv_tensors()))
        if self.tier == "checkpoint":
            out = kda_verify_step_with_checkpoints(
                *pools, self.slots, inputs, *self.workspace.layer(physical)
            )
        else:
            out, saved = kda_verify_step_readonly(*pools, self.slots, inputs)
            self.saved_inputs[physical] = saved
        out = attn.o_norm(out.reshape(batch * width, heads, dim), z)
        if self.valid_token_widths is not None:
            live = (self.valid_token_widths > 0).repeat_interleave(width)
            out = torch.where(live[:, None, None], out, 0)
        out = attn.o_proj(out.reshape(batch * width, heads * dim))
        return _reduce_mla_tp_output(attn, out).reshape(batch, width, hidden)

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
        tier = manager.select_speculative_kda_tier(
            batch, width, checkpoint_budget_bytes=checkpoint_budget_bytes
        )
        if mla_verify_fn is None:
            from .dsa_decode import dsa_verify_multi_token

            mla_verify_fn = dsa_verify_multi_token
        context = _VerifyContext(
            self, manager, slot_indices, batch, width, tier, mla_verify_inputs, mla_verify_fn, valid_token_widths
        )
        self._pending = context
        try:
            output = self.model.model(
                input_ids=input_ids, inputs_embeds=inputs_embeds,
                capture_layer_indices=capture_layer_indices,
                capture_buffers=capture_buffers, capture_spec=capture_spec, spec_verify_context=context,
            )
            hidden, captures = output if capture_layer_indices else (output, {})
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
