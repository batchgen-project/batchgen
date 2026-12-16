"""Narrow speculative factory seam; registration never chooses a fallback."""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Callable

from batchgen.contracts.spec_algorithm import (
    CapturedHiddenStates,
    CaptureSpec,
    SpecAlgorithm,
    SpecCapability,
    SpecVerifyResult,
    UnsupportedSpecModelError,
)
from batchgen.speculative.policy import AdaptiveSpecSchedulingPolicy

MODULE_CONTRACT = {
    "purpose": "Register speculative providers and construct policies and decode executors.",
    "state_lifetime": "process",
    "owned_mutable_state": (
        "_ALGORITHMS", "AcceptedKVOffload.pending", "AcceptedKVOffload.positions",
    ),
    "allowed_collaborators": (
        "batchgen.contracts.spec_algorithm",
        "batchgen.speculative.policy",
        "batchgen.speculative.algorithms.dflash",
        "batchgen.speculative.algorithms.dspark",
        "batchgen.speculative.algorithms.eagle3",
        "batchgen.speculative.algorithms.mtp",
        "batchgen.speculative.spec_adapter",
        "batchgen.speculative.vanilla_adapter",
    ),
}


def _eagle3(**kwargs):
    from batchgen.speculative.algorithms.eagle3 import Eagle3Algorithm

    return Eagle3Algorithm(**kwargs)


def _dflash(**kwargs):
    from batchgen.speculative.algorithms.dflash import (
        DFlash2Algorithm,
        DFlash2Config,
        DFlashAlgorithm,
        DFlashConfig,
    )

    cfg = kwargs.get("cfg")
    if isinstance(cfg, DFlash2Config):
        return DFlash2Algorithm(**kwargs)
    if isinstance(cfg, Mapping):
        architecture = cfg.get("architecture", "DFlashDraftModel")
        if architecture == "DFlash2DraftModel":
            return DFlash2Algorithm(**kwargs)
        if architecture != "DFlashDraftModel":
            raise ValueError(f"unknown DFlash architecture: {architecture}")
    elif cfg is not None and not isinstance(cfg, DFlashConfig):
        raise TypeError("unknown DFlash config architecture")
    return DFlashAlgorithm(**kwargs)


def _dspark(**kwargs):
    from batchgen.speculative.algorithms.dspark import DSparkAlgorithm

    return DSparkAlgorithm(**kwargs)


def _mtp(**kwargs):
    from batchgen.speculative.algorithms.mtp import NativeMtpAlgorithm

    return NativeMtpAlgorithm(**kwargs)


def _dfly(**kwargs):
    from batchgen.speculative.algorithms.mtp import HyV4DflyAlgorithm

    return HyV4DflyAlgorithm(**kwargs)


_ALGORITHMS: dict[str, Callable[..., SpecAlgorithm]] = {
    "eagle3": _eagle3,
    "dflash": _dflash,
    "dspark": _dspark,
    "mtp": _mtp,
    "dfly": _dfly,
}


def register_spec_algorithm(
    name: str, factory: Callable[..., SpecAlgorithm]
) -> None:
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ValueError(
            "algorithm name must be non-empty without surrounding whitespace"
        )
    if not callable(factory):
        raise TypeError("algorithm factory must be callable")
    if name in _ALGORITHMS:
        raise ValueError(f"speculative algorithm already registered: {name}")
    _ALGORITHMS[name] = factory


def list_spec_algorithms() -> tuple[str, ...]:
    return tuple(sorted(_ALGORITHMS))


def create_spec_algorithm(name: str, **kwargs) -> SpecAlgorithm:
    if name not in _ALGORITHMS:
        raise KeyError(f"unknown speculative algorithm: {name}")
    algorithm = _ALGORITHMS[name](**kwargs)
    if not isinstance(algorithm, SpecAlgorithm) or not isinstance(
        algorithm.capability, SpecCapability
    ):
        raise TypeError(f"invalid speculative algorithm provider: {name}")
    if algorithm.name != name:
        raise ValueError("registered name does not match algorithm identity")
    return algorithm


def create_spec_scheduling_policy(**kwargs) -> AdaptiveSpecSchedulingPolicy:
    return AdaptiveSpecSchedulingPolicy(**kwargs)


def create_decode_step_executor(*, algorithm=None, policy=None, **kwargs):
    """None explicitly selects vanilla; every named algorithm must be registered.

    Algorithms are already loaded through their load/on_prefill lifecycle by
    the composition caller. Backend callbacks and tensor state are mandatory.
    """
    if algorithm is None:
        if policy is not None:
            raise ValueError(
                "vanilla execution does not accept a speculative policy"
            )
        from batchgen.speculative.vanilla_adapter import (
            VanillaDecodeStepExecutor,
        )

        return VanillaDecodeStepExecutor(**kwargs)
    if isinstance(algorithm, str):
        algorithm = create_spec_algorithm(algorithm)
    if policy is None:
        policy = create_spec_scheduling_policy()
    from batchgen.speculative.spec_adapter import SpeculativeDecodeStepExecutor

    return SpeculativeDecodeStepExecutor(
        algorithm=algorithm, policy=policy, **kwargs
    )


def compose_model_decode_executor(
    *, model, model_name, algorithm_name, algorithm_config, state,
    prefill_view, verify_metadata, compact_fn, event_factory,
    kv_offload, resume_view, draft_path=None, load_config=None,
    engine_bindings=None, policy_options=None, max_cache_tokens=4096,
    sampling="greedy", temperature=1.0,
):
    """Load and wire one target/algorithm pair before its first decode launch.

    Phase owners supply attention metadata and prefill captures; only this
    factory chooses concrete speculative implementations. The returned executor
    also exposes the allocator lifecycle observer and exact draft allocation.
    """
    if algorithm_name not in _ALGORITHMS:
        raise ValueError(f"unknown speculative algorithm: {algorithm_name}")
    interface = model.get_spec_target_interface()
    linear, rollback, verify = validate_target(interface, algorithm_name, model_name)
    algorithm = create_spec_algorithm(
        algorithm_name, cfg=algorithm_config, max_cache_tokens=max_cache_tokens,
        sampling=sampling, temperature=temperature,
    )
    algorithm.capability.validate_model(
        model_name, has_linear_attention_state=linear,
        supports_kda_spec_rollback=rollback,
    )
    engine = target_engine(
        interface, model_name=model_name, device=state.cache_seqlens.device,
        dtype=next(iter(state.hidden_taps.values())).dtype,
        bindings={} if engine_bindings is None else engine_bindings,
        require_draft_parallel_layout=algorithm.capability.requires_draft_parallel_layout,
    )
    algorithm.load(engine, draft_path, load_config)
    algorithm.on_prefill(prefill_view, state.hidden_taps, state.last_tokens)
    target = TargetVerifyAdapter(
        verify=verify, metadata=verify_metadata,
        capture_layer_indices=algorithm.capability.hidden_state_layers,
        capture_spec=algorithm.capability.capture_spec,
        require_transaction=linear or algorithm_name == "dspark",
    )

    def forward(view, proposal):
        kv_offload.begin(view)
        return target(view, proposal)

    executor = create_decode_step_executor(
        algorithm=algorithm,
        policy=create_spec_scheduling_policy(**(policy_options or {})),
        state=state, verify_forward_fn=forward, compact_fn=compact_fn,
        event_factory=event_factory, model_name=model_name,
        has_linear_attention_state=linear, supports_kda_spec_rollback=rollback,
        retire_fn=kv_offload.retire,
    )
    executor.lifecycle_observer = SpecSequenceLifecycle(algorithm, resume_view)
    # DraftKVCacheStore allocates K and V plus one int64 length per layer.
    # Shared position/zero buffers are phase overhead, not per-row capacity.
    executor.draft_kv_bytes_per_sequence = (algorithm.cache.bytes_per_sequence if hasattr(algorithm.cache, "bytes_per_sequence") else algorithm.capability.draft_kv_layers * (
        2 * max_cache_tokens * algorithm.cfg.num_key_value_heads
        * algorithm.cfg.head_dim * next(iter(state.hidden_taps.values())).element_size() + 8
    ))
    return executor


def target_field(target, name, default=None):
    return target.get(name, default) if isinstance(target, Mapping) else getattr(target, name, default)


def validate_target(target, algorithm_name, model_name):
    """Validate checkpoint capabilities before constructing a draft head."""
    for name in ("embed_tokens", "lm_head"):
        if not callable(target_field(target, name)):
            raise UnsupportedSpecModelError(f"{model_name} requires callable {name}")
    linear = target_field(target, "has_linear_attention_state")
    if type(linear) is not bool:
        raise ValueError("target must declare has_linear_attention_state")
    rollback = target_field(target, "supports_kda_spec_rollback", False)
    if linear and rollback is not True:
        raise UnsupportedSpecModelError(f"{model_name} requires supports_kda_spec_rollback=True")
    verify = target_field(target, "verify_multi_token" if linear else "verify_forward")
    if not callable(verify):
        raise UnsupportedSpecModelError(f"{model_name} has no callable target verification")
    if algorithm_name == "mtp" and target_field(target, "mtp_head") is None:
        raise UnsupportedSpecModelError(f"{model_name} has no MTP weights")
    if algorithm_name == "dfly" and (
        target_field(target, "dfly_config") is None
        or not target_field(target, "dfly_state_dict")
    ):
        raise UnsupportedSpecModelError(f"{model_name} has no dfly_config/DFly weights")
    return linear, rollback, verify


class TargetVerifyAdapter:
    """Normalize target outputs without inspecting embedding/head weights.

    metadata(view, input_ids) binds model-owned verify arguments. Its writers
    must honor view.write_widths, including zero, before any page access.
    The returned transaction is committed only after EOS/budget clamping.
    """

    def __init__(self, *, verify, metadata, capture_layer_indices=(), capture_spec=None, require_transaction=False):
        if not callable(metadata):
            raise TypeError("target verify metadata factory is required")
        self.verify = verify
        self.metadata = metadata
        self.capture_spec = capture_spec or CaptureSpec(capture_layer_indices)
        if capture_layer_indices and capture_layer_indices != self.capture_spec.target_layer_ids:
            raise ValueError("capture layer order differs from capture spec")
        self.capture_layer_indices = self.capture_spec.target_layer_ids
        self.require_transaction = require_transaction

    def __call__(self, view, proposal):
        import torch

        ids = torch.cat((view.state.last_tokens[:, None], proposal.tokens), dim=1)
        capture_options = ({"capture_spec": self.capture_spec}
                           if self.capture_spec.stream_kind != "post_layer_partial_sum" else {})
        result = self.verify(
            input_ids=ids, capture_layer_indices=self.capture_layer_indices, **capture_options,
            **self.metadata(view, ids),
        )
        transaction = result if callable(getattr(result, "commit", None)) else None
        try:
            if self.require_transaction and (
                transaction is None or not callable(getattr(transaction, "abort", None))
            ):
                raise ValueError("stateful target must return a commit/abort transaction")
            if isinstance(result, tuple):
                logits, taps = result
            else:
                logits = target_field(result, "logits")
                taps = target_field(result, "captured_hidden_states")
            batch, width = ids.shape
            if not isinstance(logits, torch.Tensor) or logits.ndim not in (2, 3):
                raise ValueError("target logits must be [B,S,V] or [B*S,V]")
            if not isinstance(taps, Mapping):
                raise ValueError("target must return captured_hidden_states")
            if self.capture_spec.stream_kind != "post_layer_partial_sum" and getattr(taps, "capture_spec", None) != self.capture_spec:
                raise ValueError("target capture semantic contract differs from requested stream")
            normalized = CapturedHiddenStates(capture_spec=self.capture_spec)
            for layer in self.capture_layer_indices:
                # GLM publishes named captures; the other target seams use
                # integer layer ids. Both identify the same post-layer tap.
                key = layer if layer in taps else f"capture_layer_{layer:03d}_hidden"
                if key not in taps:
                    raise ValueError(f"target omitted hidden layer {layer}")
                tensor = taps[key]
                # GLM retains a singleton sequence dimension on flattened
                # queries. HY4 may instead retain its four iHC channels.
                if tensor.ndim == 3 and tensor.shape[:2] == (batch * width, 1):
                    tensor = tensor.squeeze(1)
                if tensor.ndim == 2 or tensor.shape[:2] != (batch, width):
                    tensor = tensor.reshape(batch, width, *tensor.shape[1:])
                if tensor.shape[:2] != (batch, width):
                    raise ValueError("target captures must retain every verify position")
                if self.capture_spec.hidden_width is not None and tensor.shape[-1] != self.capture_spec.hidden_width:
                    raise ValueError("target capture hidden width differs from capture spec")
                normalized[layer] = tensor
            return SpecVerifyResult(logits.reshape(batch, width, logits.shape[-1]), normalized, transaction)
        except Exception:
            if transaction is not None and callable(getattr(transaction, "abort", None)):
                transaction.abort()
            raise


class AcceptedKVOffload:
    """Retain provisional KV until count readback, then issue both host copies.

    append receives immutable CPU ids/starts/counts and primary/aux entry lists.
    It returns event-ring keyword arguments (events, task adapters, keepalives).
    record_events is DecodeRoundAsyncChannel.record_offload_events or the
    controller's equivalent. No device count is converted to a host integer.
    """

    def __init__(self, *, positions, append, record_events):
        if not callable(append) or not callable(record_events):
            raise TypeError("accepted KV append and event recorder are required")
        if any(type(k) is not int or type(v) is not int or v < 0 for k, v in positions.items()):
            raise ValueError("offload positions must be CPU sequence ids and nonnegative lengths")
        self.positions = dict(positions)
        self.append = append
        self.record_events = record_events
        self.pending = {}

    def begin(self, view):
        if view.plan.step_id in self.pending:
            raise ValueError("KV capture step already exists")
        self.pending[view.plan.step_id] = (view.plan, [], [])

    def write(self, view, manager, *, layer, slots, k, v=None, scales=None, auxiliary=False):
        """Write each row's bounded provisional prefix through the multi-token API."""
        manager.update_layer_decode_tokens(
            k, v, layer, slots, view.state.cache_seqlens,
            valid_token_widths=view.write_widths, scale_tensor=scales,
        )
        self.capture(view, layer=layer, k=k, v=v, scales=scales, auxiliary=auxiliary)

    def capture(self, view, *, layer, k, v=None, scales=None, auxiliary=False):
        plan, primary, aux = self.pending[view.plan.step_id]
        if plan != view.plan:
            raise ValueError("KV capture belongs to another launch")
        entry = (layer, k, v) if scales is None else (layer, k, v, scales)
        (aux if auxiliary else primary).append(entry)

    def retire(self, plan, outcome):
        captured, primary, aux = self.pending[plan.step_id]
        if captured != plan:
            raise ValueError("retired KV identity differs from the verified step")
        counts = outcome.retired_token_counts
        if counts is None:
            raise ValueError("KV append requires retired CPU acceptance counts")
        starts = tuple(self.positions[i] for i in plan.batch_key)
        events = self.append(
            primary_entries=tuple(primary), auxiliary_entries=tuple(aux),
            sequence_ids=plan.batch_key, raw_start_positions=starts, token_counts=counts,
        )
        self.record_events(
            step_id=plan.step_id, batch_key=plan.batch_key,
            row_epochs=plan.row_epochs, **events,
        )
        for seq, start, count in zip(plan.batch_key, starts, counts):
            self.positions[seq] = start + count
        del self.pending[plan.step_id]


class SpecSequenceLifecycle:
    """Translate allocator ids into complete, epoch-bound algorithm resume views."""

    def __init__(self, algorithm, resume_view):
        if not callable(resume_view):
            raise TypeError("resume_view must reconstruct committed tokens and hidden taps")
        self.algorithm = algorithm
        self.resume_view = resume_view

    def on_sequences_finished(self, ids):
        self.algorithm.on_sequences_finished(tuple(ids))

    def on_sequences_evicted(self, ids):
        self.algorithm.on_sequences_evicted(tuple(ids))

    def on_sequences_resumed(self, ids):
        view = self.resume_view(tuple(ids))
        if view.state.batch_key != tuple(ids):
            raise ValueError("resume view must match allocator sequence ids")
        self.algorithm.on_sequences_resumed(view, view.state.hidden_taps)


def target_engine(target, *, model_name, device, dtype, bindings, require_draft_parallel_layout=False):
    """Explicit extra bindings carry native heads and target KV selection."""
    values = dict(bindings)
    values.update(
        model_name=model_name, device=device, dtype=dtype,
        has_linear_attention_state=target_field(target, "has_linear_attention_state"),
        supports_kda_spec_rollback=target_field(target, "supports_kda_spec_rollback", False),
        target_embed_tokens=target_field(target, "embed_tokens"),
        target_lm_head=target_field(target, "lm_head"),
        target_greedy_lm_head=target_field(target, "greedy_lm_head"),
    )
    for name in ("mtp_head", "mtp_decoder", "mtp_state_dict", "mtp_context_provider",
                 "dfly_state_dict", "target_hidden_reduce", "target_kv_provider"):
        value = target_field(target, name)
        if value is not None:
            values[name] = value
    if require_draft_parallel_layout:
        values["draft_parallel_layout"] = target_field(target, "draft_parallel_layout")
        values["draft_all_reduce"] = target_field(target, "draft_all_reduce")
    return SimpleNamespace(**values)
