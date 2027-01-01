"""Pure speculative plugin seam for native MTP, EAGLE-3 and block drafters.

Device tensors, weight references and engine views remain opaque to this layer.
Plugins own draft KV and must drop/re-prime it on eviction/resume. Acceptance
updates device state without CPU readback; only accepted tokens reach host KV.

Responsibility: Define inputs and outputs for speculative algorithms.
Owns: Draft, capture and verification interfaces.
Depends on: Python dataclasses and typing.
Out of scope: Model implementations and device scheduling.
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
class CaptureSpec:
    """Ordered target feature identity, including the stream before normalization.

    ``pre_layer_hc_mean`` captures ``h.mean(dim=2)`` immediately before each
    selected backbone layer.

    Width may be unspecified for legacy post-layer callers. Released draft
    configurations always bind it, along with checkpoint provenance.
    """

    target_layer_ids: tuple[int, ...]
    stream_kind: str = "post_layer_partial_sum"
    hidden_width: int | None = None
    provenance: str = "target-post-layer"

    def __post_init__(self):
        if (not isinstance(self.target_layer_ids, tuple)
                or any(type(i) is not int or i < 0 for i in self.target_layer_ids)
                or len(set(self.target_layer_ids)) != len(self.target_layer_ids)):
            raise ValueError("capture layers must be ordered unique nonnegative integers")
        if self.stream_kind not in ("post_layer_partial_sum", "attn_res", "pre_layer_hc_mean"):
            raise ValueError(f"unsupported capture stream: {self.stream_kind}")
        if self.hidden_width is not None and (type(self.hidden_width) is not int or self.hidden_width < 1):
            raise ValueError("capture hidden width must be positive")
        if not isinstance(self.provenance, str) or not self.provenance:
            raise ValueError("capture provenance is required")

    @property
    def points(self):
        return tuple((layer, self.stream_kind, order)
                     for order, layer in enumerate(self.target_layer_ids))


class CapturedHiddenStates(dict):
    """Tensor mapping carrying the immutable meaning of its ordered features."""

    def __init__(self, values=(), *, capture_spec: CaptureSpec):
        super().__init__(values)
        self.capture_spec = capture_spec


@dataclass(frozen=True)
class DraftParallelLayout:
    """Head/MLP tensor parallelism with replicated latent KV and selector.

    Q/KV down projections, norms, context fusion and block convolutions are
    replicated. Q/KV up projections and MLP gate/up split output rows; attention
    output and MLP down split input columns, followed by a sum reduction.
    """

    tp_size: int
    tp_rank: int

    def __post_init__(self):
        if self.tp_size not in (1, 8) or type(self.tp_size) is not int:
            raise ValueError(f"unimplemented draft layout: TP{self.tp_size}")
        if type(self.tp_rank) is not int or not 0 <= self.tp_rank < self.tp_size:
            raise ValueError("invalid draft TP rank")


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
    capture_spec: CaptureSpec | None = None
    requires_draft_parallel_layout: bool = False
    prefill_history_mode: str = "hidden_and_token_history"
    fixed_verify_width: bool = False

    @property
    def retains_hidden_history(self) -> bool:
        return self.prefill_history_mode != "anchor_only"

    @property
    def retains_token_history(self) -> bool:
        return self.prefill_history_mode == "hidden_and_token_history"

    @property
    def retains_selection_history(self) -> bool:
        return self.prefill_history_mode != "anchor_only"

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
        if self.prefill_history_mode not in ("anchor_only", "hidden_history", "hidden_and_token_history"):
            raise ValueError("invalid prefill_history_mode")
        if self.has_draft_kv and self.prefill_history_mode == "anchor_only":
            raise ValueError("draft KV requires prefill history for resume")
        if self.has_draft_kv != (self.draft_kv_layers > 0):
            raise ValueError("draft KV ownership and layer count must agree")
        if self.capture_spec is None:
            object.__setattr__(self, "capture_spec", CaptureSpec(self.hidden_state_layers))
        elif self.capture_spec.target_layer_ids != self.hidden_state_layers:
            raise ValueError("capture spec and hidden-state layers must agree")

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
