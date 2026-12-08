"""Pure speculative plugin seam for native MTP, EAGLE-3 and block drafters.

Device tensors, weight references and engine views remain opaque to this layer.
Plugins own draft KV and must drop/re-prime it on eviction/resume. Acceptance
updates device state without CPU readback; only accepted tokens reach host KV.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

MODULE_CONTRACT = {
    "purpose": "Define immutable speculative capabilities, results and algorithm/policy lifecycle protocols without runtime imports.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}

SPEC_SEAM_VERSION: tuple[int, int] = (1, 0)


class UnsupportedSpecModelError(RuntimeError):
    """Raised at startup for unsupported models, including unrollbackable KDA."""


@dataclass(frozen=True)
class SpecCapability:
    """Algorithm requirements, independent of draft depth and model identity.

    Layer ids are an arbitrary ordered set, not a contiguous range. Weight
    binding flags are independent: embedded MTP weights and borrowed target
    embed/head references describe different engine obligations. Recurrent
    attention requires explicit state checkpoint/rollback support; decrementing
    cache_seqlens alone cannot restore it.
    """

    max_draft_k: int
    requires_hidden_states: bool = False
    hidden_state_layers: tuple[int, ...] = ()
    requires_rollback_via_cache_seqlens: bool = True
    supports_linear_attention_state: bool = False
    uses_target_embedded_weights: bool = False
    requires_target_embed_ref: bool = False
    requires_target_lm_head_ref: bool = False
    has_draft_kv: bool = False
    draft_kv_layers: int = 0

    def __post_init__(self) -> None:
        for name in ("max_draft_k", "draft_kv_layers"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not isinstance(self.hidden_state_layers, tuple) or any(
            type(layer) is not int or layer < 0
            for layer in self.hidden_state_layers
        ):
            raise ValueError(
                "hidden_state_layers must be a tuple of non-negative layer ids"
            )
        if len(set(self.hidden_state_layers)) != len(self.hidden_state_layers):
            raise ValueError("hidden_state_layers must not contain duplicates")
        if self.requires_hidden_states != bool(self.hidden_state_layers):
            raise ValueError(
                "hidden-state requirement and layer ids must agree"
            )
        if self.has_draft_kv != (self.draft_kv_layers > 0):
            raise ValueError("draft KV ownership and layer count must agree")

    def validate_model(
        self, model_name: str, *, has_linear_attention_state: bool,
        supports_kda_spec_rollback: bool = False,
    ) -> None:
        if type(has_linear_attention_state) is not bool or type(supports_kda_spec_rollback) is not bool:
            raise ValueError("linear-state and rollback capabilities must be explicit booleans")
        if (
            has_linear_attention_state
            and not self.supports_linear_attention_state
            and not supports_kda_spec_rollback
        ):
            raise UnsupportedSpecModelError(
                f"Speculative decoding is unsupported for {model_name}: "
                "recurrent/linear attention state requires checkpoint and rollback"
            )


@dataclass(frozen=True)
class SpecDraftPlan:
    """Opaque [rows, K] proposal in chain order, with optional sampling/tree data."""

    draft_k: int
    tokens: Any
    draft_probs: Any = None
    tree_parents: Any = None

    def __post_init__(self) -> None:
        if type(self.draft_k) is not int or self.draft_k < 0:
            raise ValueError("draft_k must be a non-negative integer")


@dataclass(frozen=True)
class SpecVerifyResult:
    """Opaque [rows, K+1, vocab] logits and layer-id -> hidden-state handles."""

    logits: Any
    hidden_taps: Mapping[int, Any]
    transaction: Any = None


@dataclass(frozen=True)
class SpecAcceptResult:
    """Dense padded tokens and per-row device counts including the bonus token.

    Counts are clamped at EOS and the decode budget; already finished rows
    produce zero. Rejected suffixes never become committed KV or host tokens.
    """

    tokens: Any
    counts: Any


@runtime_checkable
class SpecAlgorithm(Protocol):
    """Complete plugin lifecycle; implementations may never reach into a worker."""

    @property
    def name(self) -> str: ...
    @property
    def capability(self) -> SpecCapability: ...
    def load(
        self, engine: Any, draft_path: str | None, cfg: Mapping[str, Any]
    ) -> None: ...
    def on_prefill(
        self, view: Any, hidden_taps: Mapping[int, Any], first_tokens: Any
    ) -> None: ...
    def propose(
        self, view: Any, hidden_taps: Mapping[int, Any], last_tokens: Any
    ) -> SpecDraftPlan: ...
    def accept(
        self, proposal: SpecDraftPlan, verify: SpecVerifyResult, view: Any
    ) -> SpecAcceptResult: ...
    def on_commit(
        self, view: Any, acc: SpecAcceptResult, verify: SpecVerifyResult
    ) -> None: ...
    def on_sequences_finished(self, ids: Sequence[int]) -> None: ...
    def on_sequences_evicted(self, ids: Sequence[int]) -> None: ...
    def on_sequences_resumed(
        self, view: Any, hidden_taps: Mapping[int, Any]
    ) -> None: ...
    def stats(self) -> Mapping[str, Any]: ...


@runtime_checkable
class SpecSchedulingPolicy(Protocol):
    """CPU-only adaptive draft-depth policy; K=0 selects vanilla at a step boundary."""

    def decide_draft_k(
        self, step_id: int, active_count: int, capability: SpecCapability
    ) -> int: ...
    def on_step_retired(
        self, step_id: int, draft_k: int, accepted_counts: tuple[int, ...]
    ) -> None: ...
