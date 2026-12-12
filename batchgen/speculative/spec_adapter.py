"""One proposal, one target verify, one commit for every selected draft depth."""

from __future__ import annotations

from dataclasses import replace

import torch

from batchgen.contracts.spec_algorithm import (
    SpecAlgorithm,
    SpecCapability,
    SpecDraftPlan,
    SpecSchedulingPolicy,
    SpecVerifyResult,
)
from batchgen.speculative.vanilla_adapter import VanillaDecodeStepExecutor

MODULE_CONTRACT = {
    "purpose": "Execute a policy-selected speculative chain through a single clamped target verify.",
    "state_lifetime": "round",
    "owned_mutable_state": ("SpeculativeDecodeStepExecutor._verify_transaction",),
    "allowed_collaborators": (
        "batchgen.contracts.spec_algorithm",
        "batchgen.speculative.vanilla_adapter",
    ),
}


class SpeculativeDecodeStepExecutor(VanillaDecodeStepExecutor):
    """Plugins read view.draft_k, including zero, and return that exact width.

    verify_forward_fn(view, proposal) must honor view.write_mask for every KV
    pool. It returns SpecVerifyResult [B, K+1, V]. accept/on_commit may update
    private draft state only; this adapter advances shared cache lengths and
    completion state once. No ordinary decode forward follows verification.
    """

    def __init__(
        self,
        *,
        algorithm,
        policy,
        state,
        verify_forward_fn,
        compact_fn,
        event_factory,
        model_name: str,
        has_linear_attention_state: bool,
        supports_kda_spec_rollback: bool = False,
        retire_fn=None, external_readback=False, commit_observer=None,
    ):
        if not isinstance(algorithm, SpecAlgorithm) or not isinstance(
            algorithm.capability, SpecCapability
        ):
            raise TypeError(
                "algorithm must implement SpecAlgorithm with a valid capability"
            )
        if not isinstance(policy, SpecSchedulingPolicy):
            raise TypeError("policy must implement SpecSchedulingPolicy")
        if type(has_linear_attention_state) is not bool:
            raise ValueError(
                "has_linear_attention_state must be explicitly boolean"
            )
        algorithm.capability.validate_model(
            model_name, has_linear_attention_state=has_linear_attention_state,
            supports_kda_spec_rollback=supports_kda_spec_rollback,
        )
        super().__init__(
            state=state,
            forward_fn=verify_forward_fn,
            compact_fn=compact_fn,
            event_factory=event_factory, external_readback=external_readback,
        )
        self.algorithm = algorithm
        self.policy = policy
        self.retire_fn = retire_fn
        self.commit_observer = commit_observer
        self.offload_on_retirement = retire_fn is not None
        self._verify_transaction = None
        self._requires_transaction = has_linear_attention_state and supports_kda_spec_rollback

    def _select_plan(self, plan):
        if plan.draft_k > self.algorithm.capability.max_draft_k:
            raise ValueError("plan exceeds the algorithm's draft capability")
        selected = self.policy.decide_draft_k(
            plan.step_id, len(plan.batch_key), self.algorithm.capability
        )
        if (
            type(selected) is not int
            or not 0 <= selected <= self.algorithm.capability.max_draft_k
        ):
            raise ValueError("policy returned an invalid draft depth")
        k = min(plan.draft_k, selected)
        return replace(
            plan,
            draft_k=k,
            step_advance_cap=min(plan.step_advance_cap, k + 1),
            verify_write_width_cap=min(plan.verify_write_width_cap, k + 1),
        )

    def _forward_accept(self, view):
        proposal = self.algorithm.propose(
            view, view.state.hidden_taps, view.state.last_tokens
        )
        if (
            not isinstance(proposal, SpecDraftPlan)
            or proposal.draft_k != view.draft_k
        ):
            raise ValueError(
                "proposal must honor the selected draft depth, including K=0"
            )
        if (
            proposal.tokens.shape != (len(view.plan.batch_key), view.draft_k)
            or proposal.tokens.dtype != torch.int64
            or proposal.tokens.device != view.state.cache_seqlens.device
        ):
            raise ValueError(
                "proposal shape, dtype or device does not match the launch"
            )
        if proposal.tree_parents is not None:
            raise ValueError("chain executor does not support tree proposals")
        verify = self.forward_fn(view, proposal)
        if not isinstance(verify, SpecVerifyResult):
            raise TypeError("verify_forward_fn must return SpecVerifyResult")
        self._verify_transaction = verify.transaction
        if self._requires_transaction and verify.transaction is None:
            raise ValueError("KDA verification must return a commit/abort transaction")
        if (
            verify.logits.shape[:2]
            != (len(view.plan.batch_key), view.draft_k + 1)
            or verify.logits.ndim != 3
            or verify.logits.shape[-1] == 0
            or not verify.logits.is_floating_point()
            or verify.logits.device != proposal.tokens.device
        ):
            raise ValueError("verify must return exactly K+1 target positions")
        missing = (
            set(self.algorithm.capability.hidden_state_layers)
            - verify.hidden_taps.keys()
        )
        if missing:
            raise ValueError(
                f"verify omitted required hidden layers: {sorted(missing)}"
            )
        return self.algorithm.accept(proposal, verify, view), verify

    def _on_commit(self, view, acc, verify):
        self.algorithm.on_commit(view, acc, verify)
        if verify.transaction is not None:
            verify.transaction.commit(acc.counts)
            self._verify_transaction = None
        if self.commit_observer is not None:
            self.commit_observer(view, acc, verify)
        self.state = replace(self.state, hidden_taps=verify.hidden_taps)

    def launch_step(self, plan, prepared):
        try:
            return super().launch_step(plan, prepared)
        except Exception:
            if self._verify_transaction is not None:
                self._verify_transaction.abort()
                self._verify_transaction = None
            raise

    def _on_retired(self, plan, outcome):
        if self.retire_fn is not None:
            self.retire_fn(plan, outcome)
        self.policy.on_step_retired(
            plan.step_id, plan.draft_k, outcome.retired_token_counts
        )
