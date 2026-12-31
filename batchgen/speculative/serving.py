"""Loaded speculative provider bound to serving-owned storage and DMA callbacks."""
from __future__ import annotations

import json
import logging
import math
from concurrent.futures import Future
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import SimpleNamespace

import torch

from batchgen.contracts.spec_algorithm import CapturedHiddenStates, CaptureSpec
from batchgen.models.glm.glm5.releases import speculative_model_algorithms
from batchgen.models.model_identifiers import DEEPSEEK_V41_MODEL_TYPES
from batchgen.ops.sampling import resolve_request_sampling_params
from batchgen.speculative.composition import (
    AcceptedKVOffload,
    TargetVerifyAdapter,
    create_spec_algorithm,
    create_spec_scheduling_policy,
    list_spec_algorithms,
    target_engine,
    validate_target,
)
from batchgen.speculative.serving_cache import serving_draft_cache
from batchgen.speculative.spec_adapter import SpeculativeDecodeStepExecutor
from batchgen.speculative.vanilla_adapter import DecodeTensorState

MODULE_CONTRACT = {
    "purpose": "Load serving draft providers once and bind their target, host-history and retirement lifecycles.",
    "state_lifetime": "process",
    "owned_mutable_state": ("ServingSpecRuntime.algorithm", "ServingSpecRuntime.executor",
                            "ServingSpecRuntime.pending_taps", "ServingSpecRuntime.pending_logprobs",
                            "ServingSpecRuntime.sequences"),
    "allowed_collaborators": (
        "batchgen.models.glm.glm5.releases",
        "batchgen.models.model_identifiers",
        "batchgen.ops.sampling",
        "batchgen.speculative.algorithms.dspark",
        "batchgen.contracts.spec_algorithm", "batchgen.speculative.composition", "batchgen.speculative.spec_adapter",
        "batchgen.speculative.vanilla_adapter", "batchgen.speculative.algorithms.eagle3",
        "batchgen.speculative.algorithms.dflash", "batchgen.speculative.algorithms.mtp",
        "batchgen.speculative.serving_cache",
    ),
}

_MODELS = {
    "gpt-oss-120b": ("eagle3", "dflash"),
    **speculative_model_algorithms(),
    **{alias.lower(): ("dspark",) for alias in DEEPSEEK_V41_MODEL_TYPES},
    "hy_v4_flash": ("dfly",),
    "hy4-flash": ("dfly",),
    "hy4-flash-fp8": ("dfly",),
    "hy4-a49b": ("eagle3", "dflash", "dfly"),
    "hy4": ("eagle3", "dflash", "dfly"),
    "hy4-fp8": ("eagle3", "dflash", "dfly"),
    "kimi-k3.1": ("eagle3", "dflash"),
    "kimi-k3.1-pro": ("eagle3", "dflash"),
}

for _model, _algorithms in _MODELS.items():
    if not set(_algorithms) <= set(list_spec_algorithms()):
        raise ValueError(f"unregistered serving speculative provider for {_model}")


@dataclass(frozen=True)
class ServingSpecSettings:
    model_name: str
    algorithm: str
    draft_path: str | None
    num_tokens: int
    config: object | None
    capture_layer_indices: tuple[int, ...]
    kda_checkpoint_budget_bytes: int = 0

    def bind_target(self, target_config):
        if self.algorithm != "dfly":
            return self
        cfg = native_config(self, target_config)
        if self.num_tokens >= cfg.dfly_block_size:
            raise ValueError("requested draft depth exceeds checkpoint capability")
        return replace(self, capture_layer_indices=cfg.hidden_state_layers)

    @property
    def tap_retention(self):
        # Native weights may load after the first capture. Only providers that
        # can declare reduced storage before loading may opt out of history.
        if self.algorithm == "dspark":
            from batchgen.speculative.algorithms.dspark import DSparkAlgorithm
            cap = DSparkAlgorithm.capture_capability(self.config)
        elif self.algorithm == "dfly":
            if not self.capture_layer_indices:
                raise ValueError("bind DFly target before creating the tap store")
            from batchgen.speculative.algorithms.mtp import HyV4DflyAlgorithm
            cap = HyV4DflyAlgorithm.capture_capability(self.num_tokens, self.capture_layer_indices)
        else:
            return dict(retain_hidden_history=True, retain_selection_history=True)
        return dict(retain_hidden_history=cap.retains_hidden_history,
                    retain_selection_history=cap.retains_selection_history)

    @property
    def capture_spec(self):
        if self.algorithm == "dfly" and not self.capture_layer_indices:
            raise ValueError("bind DFly target before requesting capture_spec")
        return (self.config.capture_spec if hasattr(self.config, "capture_spec")
                else CaptureSpec(self.capture_layer_indices))


class ServingSpecPolicy:
    def __init__(self, control, max_draft_k):
        self.policy = create_spec_scheduling_policy(acceptance_threshold=0.1)
        self.control = control
        self.max_draft_k = max_draft_k

    def propose_draft_k(self, step_id, active_count, capability):
        capability = replace(capability, max_draft_k=min(capability.max_draft_k, self.max_draft_k))
        depth = self.policy.decide_draft_k(step_id, active_count, capability)
        return depth if active_count else capability.max_draft_k

    def decide_draft_k(self, step_id, active_count, capability):
        if self.control is None:
            return self.propose_draft_k(step_id, active_count, capability)
        # Freeze the voted decision. Retirement between vote and launch must
        # not run the adaptive policy again and diverge across DP groups.
        return min(capability.max_draft_k, self.max_draft_k, self.control.agreed_depth)

    def on_step_retired(self, *args):
        self.policy.on_step_retired(*args)


def resolve_serving_spec_settings(*, model_name, algorithm, draft_path, num_tokens,
                                  kda_checkpoint_budget_bytes=0, target_config=None,
                                  kv_dtype=torch.bfloat16):
    if type(kda_checkpoint_budget_bytes) is not int or kda_checkpoint_budget_bytes < 0:
        raise ValueError("speculative_kda_checkpoint_budget_bytes must be a nonnegative integer")
    if algorithm is None:
        if draft_path is not None or num_tokens is not None or kda_checkpoint_budget_bytes:
            raise ValueError("speculative draft model/num tokens require speculative_algorithm")
        return None
    if algorithm not in list_spec_algorithms():
        raise ValueError(f"unknown speculative algorithm: {algorithm}")
    name = Path(model_name.strip()).name.lower()
    if name not in _MODELS or algorithm not in _MODELS[name]:
        raise ValueError(f"unsupported speculative model/algorithm: {model_name}/{algorithm}")
    if kda_checkpoint_budget_bytes and name not in ("kimi-k3.1", "kimi-k3.1-pro"):
        raise ValueError("KDA checkpoint budget requires a KDA speculative target")
    if type(num_tokens) is not int or num_tokens < 1:
        raise ValueError("speculative_num_tokens must be positive")
    config = None
    if algorithm in ("eagle3", "dflash"):
        if draft_path is None:
            raise ValueError(f"{algorithm} requires a draft checkpoint")
        path = Path(draft_path)
        config_path = (path if path.is_dir() else path.parent) / "config.json"
        if not path.exists() or not config_path.is_file():
            raise ValueError("draft checkpoint and its config.json must exist before worker startup")
        weights_path = path / "model.safetensors" if path.is_dir() else path
        if not weights_path.is_file() or weights_path == config_path:
            raise ValueError("draft checkpoint weights must exist before worker startup")
        from batchgen.speculative.algorithms.dflash import (
            DFlash2Config,
            DFlashConfig,
        )
        from batchgen.speculative.algorithms.eagle3 import Eagle3Config
        values = json.loads(config_path.read_text())
        values = values.get("speculative_config", values)
        cls = Eagle3Config
        if algorithm == "eagle3":
            if "architectures" in values and values["architectures"] != ["LlamaForCausalLMEagle3"]:
                raise ValueError("eagle3 requires checkpoint architecture LlamaForCausalLMEagle3")
        else:
            architectures = values.get("architectures")
            if architectures is None and "architecture" in values:
                architectures = [values["architecture"]]
            declared = {"DFlashDraftModel": DFlashConfig, "DFlash": DFlashConfig,
                        "DFlash2DraftModel": DFlash2Config}
            if not isinstance(architectures, list) or len(architectures) != 1 or architectures[0] not in declared:
                raise ValueError(f"unknown DFlash architectures: {architectures}")
            cls = declared[architectures[0]]
        names = {f.name for f in fields(cls)}
        selected = {k: v for k, v in values.items() if k in names}
        def declared(name, value):
            if name in selected and selected[name] != value:
                raise ValueError(f"conflicting checkpoint declarations for {name}")
            selected[name] = value
        if algorithm == "eagle3":
            eagle = values.get("eagle_config", {})
            taps = eagle.get("eagle_aux_hidden_state_layer_ids")
            for flag in ("use_aux_hidden_state", "use_input_layernorm_in_first_layer",
                         "use_last_layernorm", "use_mtp_layernorm"):
                if flag in eagle:
                    declared(flag, eagle[flag])
            if selected.get("draft_vocab_size") is None:
                selected["draft_vocab_size"] = 0
            selected.setdefault("max_draft_k", max(8, num_tokens))
        else:
            dflash = values.get("dflash_config", {})
            taps = dflash.get("target_layer_ids")
            if "mask_token_id" in dflash:
                declared("mask_token_id", dflash["mask_token_id"])
            if "num_hidden_layers" in values:
                declared("num_layers", values["num_hidden_layers"])
            if cls is DFlashConfig and "fused_context" not in selected:
                fused = "dflash_config" in values
                if not fused and weights_path.suffix == ".safetensors":
                    from safetensors import safe_open

                    with safe_open(str(weights_path), framework="pt", device="cpu") as weights:
                        fused = bool({"fc.weight", "hidden_norm.weight"} & set(weights.keys()))
                selected["fused_context"] = fused
            if cls is DFlashConfig and "use_qk_norm" not in selected:
                qk_norm = values.get("model_type") == "qwen3"
                if not qk_norm and weights_path.suffix == ".safetensors":
                    from safetensors import safe_open

                    with safe_open(str(weights_path), framework="pt", device="cpu") as weights:
                        qk_norm = any(k.endswith((".q_norm.weight", ".k_norm.weight")) for k in weights.keys())
                selected["use_qk_norm"] = qk_norm
            # Released DFlash predicts tokens from mask positions, after the anchor.
            if cls is DFlashConfig:
                selected.setdefault("sample_from_anchor", False)
            else:
                if name not in ("kimi-k3.1", "kimi-k3.1-pro"):
                    raise ValueError("DFlash2 attn_res requires a Kimi-K3.1 target")
                for key in ("attention_mode", "aux_hidden_stream", "conv_group_size", "conv_kernel_size",
                            "selector_rank", "selector_top_k", "block_size"):
                    if key in dflash:
                        if key in selected and selected[key] != dflash[key]:
                            raise ValueError(f"conflicting DFlash2 config field: {key}")
                        selected[key] = dflash[key]
                if values.get("attention_bias", False) or values.get("use_qk_norm", False):
                    raise ValueError("DFlash2 MLA has no projection bias or Q/K norm")
                if values.get("is_causal", True) is not True:
                    raise ValueError("DFlash2 MLA requires causal attention")
                if "sliding_window" in values:
                    selected["attention_window"] = values["sliding_window"]
                if "base_model" in values:
                    if values["base_model"] != "moonshotai/Kimi-K3.1-Pro":
                        raise ValueError("DFlash2 checkpoint base_model differs from the target")
                    selected["capture_provenance"] = ":".join((values["base_model"], values.get("base_model_revision", "unversioned"), "DFlash2DraftModel"))
        if taps is not None:
            # Both released exporters name zero-based decoder outputs, i.e.
            # HF hidden_states[layer_id + 1], not hidden_states[layer_id].
            declared("hidden_state_layers", taps)
        rope = values.get("rope_parameters") or values.get("rope_scaling") or {}
        for source, dest in (
            ("factor", "rope_scaling_factor"), ("rope_type", "rope_type"),
            ("original_max_position_embeddings", "rope_original_context"),
            ("low_freq_factor", "rope_low_freq_factor"),
            ("high_freq_factor", "rope_high_freq_factor"),
            ("beta_fast", "rope_beta_fast"), ("beta_slow", "rope_beta_slow"),
            ("truncate", "rope_truncate"), ("attention_factor", "rope_attention_factor"),
            ("mscale", "rope_mscale"), ("mscale_all_dim", "rope_mscale_all_dim"),
            ("rope_theta", "rope_theta"),
        ):
            if source in rope and dest in names:
                declared(dest, rope[source])
        if "hidden_state_layers" not in selected:
            raise ValueError("draft config must declare target hidden_state_layers")
        selected["hidden_state_layers"] = tuple(selected["hidden_state_layers"])
        config = cls(**selected)
        max_draft_k = config.max_draft_k if algorithm == "eagle3" else config.block_size - 1
        if num_tokens > max_draft_k:
            raise ValueError("requested draft depth exceeds checkpoint capability")
        layers = config.hidden_state_layers
    else:
        if draft_path is not None:
            raise ValueError("native speculative heads use the target checkpoint")
        if algorithm == "dspark":
            from batchgen.speculative.algorithms.dspark import DSparkConfig
            config = DSparkConfig()
            if num_tokens > config.block_size:
                raise ValueError("requested draft depth exceeds checkpoint capability")
            layers = config.target_layer_ids
        else:
            from batchgen.speculative.algorithms.mtp import NativeMtpConfig
            # MTP consumes the preceding target layer. DFly needs checkpoint metadata
            # which the worker obtains from the model initializer before prefill.
            layers = NativeMtpConfig.hidden_state_layers if algorithm == "mtp" else ()
            if algorithm == "dfly":
                _validate_dfly_kv(kv_dtype, model_name=model_name, target_config=target_config)
    settings = ServingSpecSettings(model_name, algorithm, draft_path, num_tokens, config, layers,
                                   kda_checkpoint_budget_bytes)
    return settings if target_config is None else settings.bind_target(target_config)


_FLASH_DFLY_MODELS = frozenset(("hy_v4_flash", "hy4-flash", "hy4-flash-fp8"))


def _is_flash_dfly_model(model_name=None, target_config=None):
    if getattr(target_config, "model_type", None) == "hy_v4_flash":
        return True
    if not model_name:
        return False
    return Path(model_name.strip()).name.lower() in _FLASH_DFLY_MODELS


def _validate_dfly_kv(dtype, *, model_name=None, target_config=None):
    if dtype in (torch.bfloat16, "bf16", "bfloat16"):
        return
    is_flash = _is_flash_dfly_model(model_name, target_config)
    if is_flash and dtype in (torch.uint8, "uint8", "fp8_ds_mla"):
        return
    expected = "BF16 or fp8_ds_mla" if is_flash else "unpacked BF16"
    raise ValueError(f"DFly requires {expected} target KV, got kv_dtype={dtype!r}")


def _native_theta(target):
    # Per-attention RoPE supersedes the inherited, generic model default.
    params = getattr(target, "rope_parameters", None)
    if getattr(target, "model_type", None) == "hy_v4_flash" or (
        isinstance(params, dict) and "deepseek_sparse_attention" in params
    ):
        dsa = params.get("deepseek_sparse_attention") if isinstance(params, dict) else None
        theta = dsa.get("rope_theta") if isinstance(dsa, dict) else None
    else:
        theta = getattr(target, "rope_theta", None)
    if type(theta) not in (float, int) or not math.isfinite(theta) or theta <= 0:
        raise ValueError("native rope_theta must be a finite positive number")
    return theta


def native_config(settings, target_config):
    if settings.algorithm == "dspark":
        from batchgen.speculative.algorithms.dspark import DSparkConfig
        return settings.config or DSparkConfig()
    from batchgen.speculative.algorithms.mtp import (
        HyV4DflyConfig,
        NativeMtpConfig,
    )
    values = dict(
        hidden_size=target_config.hidden_size,
        intermediate_size=target_config.intermediate_size,
        num_attention_heads=target_config.num_attention_heads,
        num_key_value_heads=1,
        head_dim=target_config.kv_lora_rank + target_config.qk_rope_head_dim,
        vocab_size=target_config.vocab_size,
        rms_norm_eps=target_config.rms_norm_eps,
        rope_theta=_native_theta(target_config),
    )
    if settings.algorithm == "mtp":
        return NativeMtpConfig(**values, max_draft_k=settings.num_tokens)
    _validate_dfly_kv(
        getattr(target_config, "kv_dtype", torch.bfloat16),
        model_name=settings.model_name,
        target_config=target_config,
    )
    declared = getattr(target_config, "dfly_config", None)
    if not isinstance(declared, dict) or not declared:
        raise ValueError("DFly requires a nonempty dfly_config")
    for name in ("q_lora_rank", "kv_lora_rank", "qk_nope_head_dim",
                 "qk_rope_head_dim", "v_head_dim", "hc_mult"):
        values[name] = getattr(target_config, name)
    for name in ("dfly_num_hidden_layers", "dfly_block_size"):
        if name not in declared:
            raise ValueError(f"missing {name}")
    dfly_inter = declared.get("dfly_intermediate_size")
    if dfly_inter is not None:
        values["intermediate_size"] = dfly_inter
    elif getattr(target_config, "model_type", None) == "hy_v4_flash":
        # Official Hy4-flash / Hy4-flash-FP8 config.json omits dfly_intermediate_size
        # while shipping dense DFly MLP projections of width 3 * hidden_size (9216 vs
        # layer-0 dense intermediate_size=13824).
        values["intermediate_size"] = 3 * target_config.hidden_size
    for field in fields(HyV4DflyConfig):
        if field.name.startswith("dfly_") and field.name in declared:
            values[field.name] = declared[field.name]
    depth = getattr(target_config, "num_hidden_layers", None)
    if hasattr(target_config, "num_hidden_layers") and (type(depth) is not int or depth <= 0):
        raise ValueError("invalid target num_hidden_layers")
    for key in ("dfly_target_kv_layers", "dfly_target_index_layer"):
        layers = declared.get(key)
        if not isinstance(layers, (list, tuple)) or not layers or any(
            type(i) is not int or i < 0 or (depth is not None and i >= depth) for i in layers
        ):
            raise ValueError(f"invalid {key}")
        values[key] = tuple(layers)
    anchor = declared.get("dfly_anchor_layer", getattr(target_config, "dfly_anchor_layer",
                                                        max(values["dfly_target_kv_layers"])))
    taps = declared.get("hidden_state_layers", (anchor,))
    if not isinstance(taps, (tuple, list)) or len(taps) != 1 or type(taps[0]) is not int or (
        depth is not None and taps[0] >= depth
    ):
        raise ValueError("invalid DFly anchor layer")
    if ("dfly_anchor_layer" in declared or hasattr(target_config, "dfly_anchor_layer")) and taps[0] != anchor:
        raise ValueError("conflicting DFly anchor layers")
    values["hidden_state_layers"] = tuple(taps)
    hc_inter = declared.get("hidden_correction_intermediate_size")
    if hc_inter is None:
        hc_inter = getattr(target_config, "hidden_correction_intermediate_size", None)
    values["hidden_correction_intermediate_size"] = (
        target_config.hidden_size if hc_inter is None else hc_inter
    )
    topk = getattr(target_config, "index_topk", None)
    if "dfly_target_index_topk" in declared and (
        declared["dfly_target_index_topk"] is None or
        (topk is not None and declared["dfly_target_index_topk"] != topk)
    ):
        raise ValueError("dfly_target_index_topk must match the shared target index_topk")
    values.setdefault("dfly_target_index_topk", topk)
    if hasattr(target_config, "sandwich_norm") and (
        values.get("dfly_post_proj_norm", target_config.sandwich_norm) != target_config.sandwich_norm
    ):
        raise ValueError("conflicting DFly post_proj_norm and sandwich_norm")
    values.setdefault("dfly_post_proj_norm", getattr(target_config, "sandwich_norm", False))
    # A49B explicitly excludes every draft projection from target quantization.
    precision = getattr(target_config, "quantization", None)
    if getattr(target_config, "model_type", None) == "hy_v4_vl":
        precision = "bf16"
    if precision is not None and values.get("dfly_quantization", precision) != precision:
        raise ValueError("conflicting DFly checkpoint quantization")
    values.setdefault("dfly_quantization", precision)
    return HyV4DflyConfig(**values)


def compact_state(state, permutation, *, batch_key, row_epochs):
    names = ("cache_seqlens", "remaining_budget", "row_finished_mask", "last_tokens")
    taps = {k: v.index_select(0, permutation) for k, v in state.hidden_taps.items()}
    if isinstance(state.hidden_taps, CapturedHiddenStates):
        taps = CapturedHiddenStates(taps, capture_spec=state.hidden_taps.capture_spec)
    return replace(state, batch_key=batch_key, row_epochs=row_epochs,
                   **{name: getattr(state, name).index_select(0, permutation) for name in names},
                   eos_enabled=None if state.eos_enabled is None else state.eos_enabled.index_select(0, permutation),
                   hidden_taps=taps)


@dataclass(frozen=True)
class _DSparkHostView:
    """Translate accepted FP8 window prefixes to native single-token writes."""
    host: object
    owner: bool

    def async_append_decode_kv_to_host_variable_count_batched_kernel(
        self, *, entries, sequence_ids, raw_start_positions, token_counts,
    ):
        if not self.owner or not any(token_counts):
            if not self.owner and entries:
                raise ValueError("only the attention TP leader may offload DSpark KV")
            task = Future()
            task.set_result(None)
            return task
        if not entries:
            raise ValueError("accepted DSpark tokens require window KV")
        # The variable-count kernel requires BF16 for interleaved pages.
        # The single-token batched kernel accepts native FP8 records. Give
        # each accepted token a distinct (sequence, position) destination.
        sample = entries[0][1]
        width = sample.size(1)
        rows, ids, starts = [], [], []
        for row, (sid, start, count) in enumerate(zip(
            sequence_ids, raw_start_positions, token_counts, strict=True
        )):
            if not 0 <= count <= width:
                raise ValueError("invalid DSpark accepted prefix")
            rows.extend(range(row * width, row * width + count))
            ids.extend([sid] * count)
            starts.extend(range(start, start + count))
        indices = torch.tensor(rows, dtype=torch.long, device="cpu", pin_memory=sample.is_cuda)
        indices = indices.to(sample.device, non_blocking=True)
        packed = []
        for layer, k, v in entries:
            if (k.shape != (len(sequence_ids), width, 1, 528)
                    or k.dtype != torch.float8_e4m3fn or v is not None):
                raise ValueError("expected interleaved DSpark FP8 window records")
            data = k.view(torch.uint8).flatten(0, 1).index_select(0, indices)
            packed.append((layer, data.view(k.dtype).unsqueeze(1), None))
        return self.host.async_append_decode_kv_to_host_batched_kernel(
            entries=packed, sequence_ids=ids, sequence_lengths=starts)


def dspark_host_append(append, control):
    """Preserve the worker's task and event adapters around the FP8 host view."""
    if not hasattr(append, "host"):
        return append
    owner = control is None or control.rank % control.tp_size == 0
    return type(append)(_DSparkHostView(append.host, owner))


class ServingSpecRuntime:
    def __init__(self, *, settings, model, store, device, max_cache_tokens,
                 contexts_factory, max_rows, native_resources_factory, eos_token_ids=(),
                 logprobs_lookup=None):
        self.settings, self.model, self.store = settings, model, store
        if store.capture_spec != settings.capture_spec:
            raise ValueError("serving store capture spec differs from the draft checkpoint")
        self.device = torch.device(device)
        self.eos_token_ids = tuple(eos_token_ids)
        self.max_rows = max_rows
        with torch.inference_mode(False):
            self._completion_staging = tuple(torch.empty(max_rows, dtype=torch.bool, device="cpu",
                                                         pin_memory=self.device.type == "cuda") for _ in range(2))
            self._completion_lengths = tuple(torch.empty(max_rows, dtype=torch.int32, device="cpu",
                                                         pin_memory=self.device.type == "cuda") for _ in range(2))
        self._completion_slot = 0
        self.contexts_factory = contexts_factory
        self.contexts = None
        self.pending_taps = {}
        self.logprobs_lookup = logprobs_lookup
        self.pending_logprobs = {}
        self.sequences = {}
        self.executor = None
        self.control = None
        self.interface = model.get_spec_target_interface()
        self.linear, self.rollback, self.verify = validate_target(
            self.interface, settings.algorithm, settings.model_name,
        )
        self.target_state_allocation_bytes = 0
        if self.linear:
            self.target_state_allocation_bytes = self.interface.reserve_speculative_state(
                max_batch=max_rows, max_verify_width=settings.num_tokens + 1,
                checkpoint_budget_bytes=settings.kda_checkpoint_budget_bytes,
            )
            logging.info("Speculative KDA checkpoint workspace: %d bytes per rank; "
                         "verification blocks beyond that budget use readonly recompute",
                         self.target_state_allocation_bytes)
        config = settings.config or native_config(settings, model.config)
        if settings.algorithm == "dfly" and config.hidden_state_layers != settings.capture_layer_indices:
            raise ValueError("DFly capture layers differ from target configuration")
        self.algorithm = create_spec_algorithm(settings.algorithm, cfg=config,
                                               max_cache_tokens=max_cache_tokens + settings.num_tokens)
        if settings.num_tokens > self.algorithm.capability.max_draft_k:
            raise ValueError("requested draft depth exceeds checkpoint capability")
        engine = target_engine(
            self.interface, model_name=settings.model_name, device=self.device, dtype=torch.bfloat16,
            require_draft_parallel_layout=self.algorithm.capability.requires_draft_parallel_layout,
            bindings=dict(mtp_context_provider=self.mtp_context,
                          target_kv_provider=self.target_kv,
                          target_hidden_reduce=getattr(model.model, "hc_head", None)),
        )
        if self.algorithm.capability.requires_draft_parallel_layout:
            logging.info("Speculative draft parallel layout: %s", engine.draft_parallel_layout)
        self.algorithm.load(engine, settings.draft_path)
        cap = self.algorithm.capability
        if hasattr(self.store, "configure_retention"):
            self.store.configure_retention(
                retain_hidden_history=cap.retains_hidden_history,
                retain_selection_history=cap.retains_selection_history,
            )
        self.native_resources, native_bytes = native_resources_factory(
            settings=settings, model=model, max_rows=max_rows,
            max_cache_tokens=max_cache_tokens + settings.num_tokens, device=self.device)
        if self.native_resources is not None:
            self.algorithm.cache = self.native_resources
        elif self.algorithm.capability.has_draft_kv:
            self.algorithm.cache = serving_draft_cache(self.algorithm.cache)
            self.algorithm.cache.reserve(
                max_rows, self.algorithm.capability.draft_kv_layers,
                *self.algorithm.cache_geometry, torch.bfloat16, self.device,
            )
        # Count unique allocations, including mixed released dtypes and shared
        # position buffers. Borrowed target-head storage was already measured.
        borrowed = {p.untyped_storage().data_ptr() for p in model.parameters()}
        allocations = {p.untyped_storage().data_ptr(): p.untyped_storage().nbytes()
                       for p in (*self.algorithm.head.parameters(), *self.algorithm.head.buffers())
                       if p.untyped_storage().data_ptr() not in borrowed}
        self.draft_allocation_bytes = (sum(allocations.values()) + self.algorithm.cache.reserved_bytes
                                       + native_bytes + self.target_state_allocation_bytes)
        self.resident_draft_allocation_bytes = self.draft_allocation_bytes
        if hasattr(self.algorithm.cache, "bytes_per_sequence"):
            # Sliding MLA storage is fully resident and measured above. Target
            # pages incur no additional draft allocation or speculative headroom.
            self.draft_bytes_per_token = self.algorithm.cache.bytes_per_token
            self.draft_pool_bytes_per_token = 0
            self.draft_headroom_tokens = 0
            return
        self.draft_bytes_per_token = (config.head_dim * 2 if self.native_resources is not None else
            2 * self.algorithm.capability.draft_kv_layers * config.num_key_value_heads * config.head_dim * 2)
        self.draft_pool_bytes_per_token = self.draft_bytes_per_token
        # At most one target page plus two outstanding verify blocks per row.
        page = 64
        self.draft_headroom_tokens = max_rows * ((page + 2 * (settings.num_tokens + 1) + page - 1) // page) * page
        self.draft_allocation_bytes += self.draft_headroom_tokens * self.draft_bytes_per_token

    def mtp_context(self, **kwargs):
        if self.control is not None:
            self.control.bind_tokens(kwargs["positions"].numel(), width=kwargs["positions"].shape[1])
        return self.contexts.mtp_context(**kwargs)

    def target_kv(self, *args, **kwargs):
        return self.contexts.target_kv(*args, **kwargs)

    def prewarm_verify_graphs(self, *, primary, auxiliary, max_seqlen):
        """Startup lifecycle hook; model-specific capture stays behind its interface."""
        prewarm = getattr(self.interface, "prewarm_verify_graphs", None)
        if prewarm is not None:
            return prewarm(primary=primary, auxiliary=auxiliary, max_seqlen=max_seqlen,
                    width=self.settings.num_tokens + 1, max_batch=self.max_rows,
                    capture_spec=self.settings.capture_spec)

    @property
    def has_captured_verify_graphs(self) -> bool:
        return bool(getattr(self.interface, "has_captured_verify_graphs", False))

    def release_verify_graphs(self) -> None:
        release = getattr(self.interface, "release_verify_graphs", None)
        if callable(release):
            release()

    def bind_pools(self, *, primary, auxiliary, append, record_events, max_seqlen):
        if self.settings.algorithm == "dfly":
            _validate_dfly_kv(primary.config.kv_dtype, model_name=self.settings.model_name)
        self.draft_token_budget = primary.config.num_pages * primary.config.page_size_tokens + self.draft_headroom_tokens
        if self.native_resources is not None:
            self.native_resources.configure_capacity(self.draft_token_budget)
        if self.settings.algorithm == "dspark":
            append = dspark_host_append(append, self.control)
        self.offload = AcceptedKVOffload(positions={}, append=append, record_events=record_events)
        self.contexts = self.contexts_factory(
            model=self.model, model_name=self.settings.model_name, primary=primary,
            auxiliary=auxiliary, capture=self.offload.capture, max_seqlen=max_seqlen,
            native_resources=self.native_resources, interface=self.interface,
            collapse_ihc=not (self.settings.algorithm == "dfly" and self.algorithm.cfg.dfly_enable_ihc),
        )

    def bind_rows(self, sequences, *, batch_key, row_epochs, model_context_length,
                  deadline_check=None, shutdown_probe=None):
        if self.pending_taps or self.pending_logprobs or self.algorithm._pending:
            raise RuntimeError("cannot bind before speculative retirement")
        self.pending_logprobs.clear()
        if (tuple(seq.global_idx for seq in sequences) != tuple(batch_key)
                or len(row_epochs) != len(batch_key) or len(set(batch_key)) != len(batch_key)):
            raise ValueError("serving sequence identities and row metadata disagree")
        if self.control is not None:
            self.algorithm.uniform = self.control.uniform
        # Page-table slots and row epochs can change without evicting sequence
        # state. Only a departed/replaced identity loses its draft KV.
        incoming = {seq.global_idx: seq for seq in sequences}
        departed = tuple(sid for sid in self.algorithm._rows
                         if sid not in incoming or self.sequences[sid].uuid != incoming[sid].uuid)
        if departed:
            self.algorithm.on_sequences_evicted(departed)
        new_rows = [row for row, sid in enumerate(batch_key) if sid not in self.algorithm._rows]
        for sid, epoch in zip(batch_key, row_epochs):
            if sid in self.algorithm._rows:
                self.algorithm._rows[sid] = (epoch, self.algorithm._rows[sid][1])
        self.sequences.update(incoming)
        try:
            temperatures, top_ps, top_ks = resolve_request_sampling_params(sequences)
        except ValueError as exc:
            raise ValueError("invalid per-request speculative sampling parameters") from exc
        self.algorithm.sampling = "stochastic" if any(t > 0 for t in temperatures) else "greedy"
        if self.control is not None:
            self.control.validate_sampling(self.algorithm.sampling,
                deadline_check=deadline_check, shutdown_probe=shutdown_probe)
        self.algorithm.sampling_parameters = (
            torch.tensor(temperatures, dtype=torch.float32, device=self.device),
            torch.tensor(top_ps, dtype=torch.float32, device=self.device),
            torch.tensor(top_ks, dtype=torch.int64, device=self.device),
        )
        uuids = tuple(seq.uuid for seq in sequences)
        entries = [self.store.entries[u] for u in uuids]
        lengths = [entry.input_ids.numel() for entry in entries]
        for entry in entries:
            self.store._validate_entry(entry)
        taps = {
            layer: torch.stack([entry.hidden_taps[layer] for entry in entries])[:, None].to(self.device)
            for layer in self.settings.capture_layer_indices
        } if entries else {
            layer: torch.empty((0, 1, *((self.algorithm.cfg.hc_mult,) if
                               self.settings.algorithm == "dfly" and self.algorithm.cfg.dfly_enable_ihc else ()),
                                self.settings.capture_spec.hidden_width or self.algorithm.cfg.hidden_size),
                               dtype=torch.bfloat16, device=self.device)
            for layer in self.settings.capture_layer_indices
        }
        # Host context counts include the sampled anchor; KV prefixes exclude it.
        for seq, length in zip(sequences, lengths):
            if seq.current_context_length != length + 1:
                raise ValueError("host features and serving context are not aligned to the anchor")
        state = DecodeTensorState(
            batch_key, row_epochs,
            torch.tensor(lengths, dtype=torch.int32, device=self.device),
            torch.tensor([min(seq.max_decode_length - seq.decoded_length,
                              model_context_length - seq.current_context_length) for seq in sequences],
                         dtype=torch.int32, device=self.device),
            torch.tensor([seq.eos_reached or seq._rep_detected for seq in sequences], dtype=torch.bool, device=self.device),
            torch.tensor([entry.last_token for entry in entries], dtype=torch.int64, device=self.device),
            CapturedHiddenStates(taps, capture_spec=self.settings.capture_spec), self.eos_token_ids,
            torch.tensor([not seq.ignore_eos for seq in sequences], dtype=torch.bool, device=self.device),
        )
        cap = self.algorithm.capability
        if cap.has_draft_kv:
            page = 64
            capacities = {sid: min(self.algorithm.cache.max_tokens,
                ((length + page + 2 * (self.settings.num_tokens + 1) + page - 1) // page) * page)
                for sid, length in zip(batch_key, lengths)}
            self.algorithm.cache.prepare_rows(capacities, token_budget=self.draft_token_budget)

        new_lengths = [lengths[row] for row in new_rows]
        history_width = max(new_lengths, default=0)
        prefill_rows = len(new_rows)
        if cap.retains_hidden_history:
            new_uuids = tuple(uuids[row] for row in new_rows)
            host_taps, ids = self.store.restore(
                new_uuids, device="cpu", include_ids=cap.retains_token_history,
            )
            # Empty peers must replay the same native MoE tiles as active peers.
            prefill_rows = max(1, prefill_rows)
            if self.control is not None:
                hooks = dict(deadline_check=deadline_check, shutdown_probe=shutdown_probe)
                self.control.bind_rows(len(new_rows), **hooks)
                history_width = self.control.history_width(history_width, **hooks)
                prefill_rows = self.control.history_width(prefill_rows, **hooks)
        if history_width:
            permutation = torch.tensor(new_rows, dtype=torch.int64, device=self.device)
            prefill_state = compact_state(
                state, permutation, batch_key=tuple(batch_key[row] for row in new_rows),
                row_epochs=tuple(row_epochs[row] for row in new_rows),
            )
            prefill = SimpleNamespace(state=prefill_state, anchor_only_taps=True,
                                      history_width=history_width, prefill_rows=prefill_rows)
            if cap.retains_hidden_history:
                self.contexts.bind_rows(
                    [entries[row] for row in new_rows], new_lengths, self.device,
                    retain_selection_history=cap.retains_selection_history,
                )
                if self.native_resources is not None:
                    self.native_resources.bind_slots(prefill_state.batch_key)
                prefill.input_ids = ids
                prefill.host_hidden_taps = host_taps
                prefill.host_lengths = tuple(new_lengths)
            self.algorithm.on_prefill(prefill, prefill_state.hidden_taps, prefill_state.last_tokens)
        self.contexts.bind_rows(entries, lengths, self.device,
                                retain_selection_history=cap.retains_selection_history)
        if self.native_resources is not None:
            self.native_resources.bind_slots(batch_key)
        if self.control is not None:
            self.control.bind_rows(len(batch_key), deadline_check=deadline_check, shutdown_probe=shutdown_probe)
        self.store.reserve_staging(
            max_rows=self.max_rows, max_width=self.settings.num_tokens + 1,
            tap_shapes={layer: (tuple(t.shape[2:]), t.dtype) for layer, t in taps.items()},
            selection_widths={layer: values.shape[-1] for layer, values in self.contexts.committed_topk.items()},
            pin_memory=self.device.type == "cuda",
        )
        self.offload.positions.update(dict(zip(batch_key, lengths)))
        target = TargetVerifyAdapter(verify=self.verify, metadata=self.contexts.metadata,
                                     capture_layer_indices=self.settings.capture_layer_indices,
                                     capture_spec=self.settings.capture_spec,
                                     require_transaction=self.linear or self.settings.algorithm == "dspark")
        def forward(view, proposal):
            self.offload.begin(view)
            if self.control is None:
                return target(view, proposal)
            self.control.bind_tokens(len(view.plan.batch_key) * (view.draft_k + 1), width=view.draft_k + 1)
            self.control.begin_forward(carry=True)
            result = target(view, proposal)
            self.control.end_forward()
            return result
        self.executor = SpeculativeDecodeStepExecutor(
            algorithm=self.algorithm,
            policy=ServingSpecPolicy(self.control, self.settings.num_tokens), state=state,
            verify_forward_fn=forward, compact_fn=compact_state,
            event_factory=lambda accepted, finished: None, external_readback=True,
            model_name=self.settings.model_name, has_linear_attention_state=self.linear,
            supports_kda_spec_rollback=self.rollback, retire_fn=self.offload.retire,
            commit_observer=self.stage_taps,
        )
        return self.executor

    def begin_step(self):
        self.contexts.last_topk.clear()
        if self.control is not None:
            self.control.begin_step()
            if self.settings.algorithm == "dspark":
                # The three EP draft rounds precede verify's count binding.
                width = self.algorithm.cfg.block_size
                self.control.bind_tokens(len(self.executor.state.batch_key) * width, width=width)

    def stage_taps(self, view, accepted, verify):
        if self.control is not None:
            self.control.end_step()
        if self.logprobs_lookup is not None:
            rows = {}
            for row, sid in enumerate(view.plan.batch_key):
                uuid = self.sequences[sid].uuid
                history = self.logprobs_lookup(uuid)
                if history is not None:
                    rows[row] = (uuid, history)
            if rows:
                self.pending_logprobs[view.plan.step_id] = {
                    row: (uuid, tuple(history.stage_packet(history.k, verify.logits[row, col],
                                                          accepted.tokens[row, col])
                                      for col in range(verify.logits.shape[1])))
                    for row, (uuid, history) in rows.items()
                }
        # The written inputs are anchor + drafts; the new bonus is not KV yet.
        inputs = torch.cat((view.state.last_tokens[:, None], accepted.tokens[:, :-1]), 1)
        self.pending_taps[view.plan.step_id] = (
            tuple(self.sequences[i].uuid for i in view.plan.batch_key),
            self.store.stage(verify.hidden_taps, inputs,
                             self.contexts.accepted_selections(
                                 view, accepted.counts,
                                 latest_only=not getattr(self.store, "retain_selection_history", True),
                             )),
        )

    def bind_retired_logprobs(self, step_id, sequences, accepted_counts):
        staged = self.pending_logprobs.pop(step_id, None)
        if staged:
            for row, (uuid, packets) in staged.items():
                seq = sequences[row]
                if seq.uuid != uuid:
                    raise RuntimeError("retired logprob row identity differs from the launched sequence")
                history = self.logprobs_lookup(uuid)
                if history is not None:
                    for col in range(min(accepted_counts[row], len(packets))):
                        history.bind_pending(seq.decoded_length + col, packets[col])

    def retire_tokens(self, step_id, token_rows, counts, raw_counts=None):
        uuids, staged = self.pending_taps.pop(step_id)
        self.store.retire(uuids, staged, token_rows, counts, raw_counts=raw_counts)

    def publish_cpu_completion(self, flags):
        state = self.executor.state
        host = self._completion_staging[self._completion_slot][:len(flags)]
        lengths = self._completion_lengths[self._completion_slot][:len(flags)]
        self._completion_slot = (self._completion_slot + 1) % 2
        for row, (sid, flag) in enumerate(zip(state.batch_key, flags, strict=True)):
            host[row] = flag
            lengths[row] = self.sequences[sid].current_context_length - 1
        mask = host.to(self.device, non_blocking=True)
        finished = state.row_finished_mask | mask
        # A CPU stop can shorten an already committed device block. Its KV
        # and recurrent storage will be reclaimed, not resumed. Close the
        # logical bounds at the visible prefix, including for an already
        # launched lookahead step that must retire with zero visible tokens.
        cache_seqlens = torch.where(mask, lengths.to(self.device, non_blocking=True), state.cache_seqlens)
        self.executor.state = replace(state, row_finished_mask=finished,
                                      cache_seqlens=cache_seqlens,
                                      remaining_budget=torch.where(finished, 0, state.remaining_budget))

    def on_sequences_evicted(self, ids):
        owned = tuple(i for i in ids if i in self.algorithm._rows)
        if owned:
            self.algorithm.on_sequences_evicted(owned)
        self.store.on_sequences_evicted([self.sequences[i].uuid for i in ids if i in self.sequences])

    def on_sequences_resumed(self, ids):
        # New epochs are assigned by StepScheduler.bind after allocator changes.
        # A restored target may have advanced while its draft copy was absent.
        # Invalidate only these identities; page extensions do not call resume.
        owned = tuple(i for i in ids if i in self.algorithm._rows)
        if owned:
            self.algorithm.on_sequences_evicted(owned)

    def on_sequences_finished(self, ids):
        owned = tuple(i for i in ids if i in self.algorithm._rows)
        if owned:
            self.algorithm.on_sequences_finished(owned)
        self.store.on_sequences_finished([self.sequences[i].uuid for i in ids if i in self.sequences])
        for i in ids:
            self.sequences.pop(i, None)
