# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #

"""Kimi-K3 MXFP4 routed-expert ingest contract.

Single source of truth for how a routed expert's ``(weight_packed, weight_scale)``
couples are named, shaped, typed and validated between the checkpoint and the
fused MXFP4-dequant grouped GEMM.

NOTHING HERE DEQUANTIZES.  K3 keeps routed-expert weights MXFP4-packed end to
end (PREFILL_PLAN.md §0.1b): checkpoint bytes -> converted .bin -> host SHM ->
H2D memcpy -> GPU ring slot -> fused dequant inside the GEMM's K-loop.  Host-side
dequantization is 3.765x the bytes (17.55 MB -> 66.06 MB per expert) and puts the
model 2.6x over the 2.147 TB host ceiling.

The packed/scale couple is kept together BY CONSTRUCTION, not by new machinery:
both members carry the same ``module_key``, so ``Parameter_Server.cpp:357-366``
files them into one host module map, ``HtoD_Engine.cu:439-452`` copies them into
one GPU slot, and ``GPU_Weight_Buffer.cpp:294-306`` publishes that slot exactly
once.  No consumer can observe packed-without-scale.

Format facts, read out of the released checkpoint (not from the modeling files,
which contain zero dequant code):

  * ``quant_method`` "compressed-tensors", ``format`` "mxfp4-pack-quantized",
    ``group_size`` 32, ``num_bits`` 4, ``type`` "float", ``symmetric`` true,
    ``scale_dtype`` "torch.uint8" (E8M0), ``input_activations`` **null**.
    Weight-only W4A16 — activations stay BF16.
  * The declaration is NESTED at ``config["text_config"]["quantization_config"]``;
    ``KimiLinearConfig.from_hf_dict`` flattens ``text_config``, so a config built
    any other way arrives here with ``quantization_config is None`` and is
    rejected rather than treated as unquantized.
  * Per expert: ``w1``/``w3`` packed U8[3072,1792] + scale U8[3072,112] (K=3584);
    ``w2`` packed U8[3584,1536] + scale U8[3584,96] (K=3072).  17,547,264 B.
"""

from typing import Any, Dict, List, Optional, Sequence

import torch


class K3QuantContractError(RuntimeError):
    """Raised whenever the checkpoint or a GPU slot violates the contract.

    Never downgraded to a warning: a violation here is the silent-wrong-weights
    class (in-repo postmortem: ``models/glm/glm5/glm5_initializer.py:141-146``).
    """


# --------------------------------------------------------------------------- #
#  Declared format                                                             #
# --------------------------------------------------------------------------- #

#: The fused GEMM hardcodes ``num_k_blocks = K // 32``
#: (``batchgen/ops/moe/mxfp4_grouped_gemm.py:578``); any other group size is a
#: different kernel.
MXFP4_GROUP_SIZE = 32
#: Two E2M1 codes per uint8.
MXFP4_PACK_FACTOR = 2
MXFP4_QUANT_METHOD = "compressed-tensors"
MXFP4_FORMAT_SUBSTR = "mxfp4"
#: Packed codes AND E8M0 scales are both uint8 in K3 — unlike K2.5, where the
#: scale is BF16.
MXFP4_DTYPE = torch.uint8

#: task #53 (V1 offline marlin). When True, the converter emits routed-
#: expert weights in marlin tile order (int32 qw + marlin-order uint8 E8M0
#: scale, +0 host bytes) and the serving paths consume marlin directly:
#: DECODE direct-copies (get_tensor exposes the true int32 dtype), PREFILL
#: reinterprets the packed-shaped uint8 GPU slot bytes as marlin and SKIPS
#: the per-forward repack. The converter flag (kimi_parameter_server) reads
#: THIS constant, so a fresh conversion always matches. FLIPPING THIS
#: REQUIRES RE-CONVERTING (a stale converted_ckpt is reused if present).
K3_ROUTED_EXPERTS_MARLIN = True

#: The stored layouts `--expert-weight-layout` can resolve to. "marlin" is
#: task #53's offline marlin tile order; "native" is the checkpoint's own
#: MXFP4 packing ([n_out, k_in//2] uint8 + [n_out, k_in//32] E8M0), with w2
#: stored TRANSPOSED ([k_in//2, n_out]) so a TP slice along the intermediate
#: dim is one contiguous host block for every projection.
EXPERT_WEIGHT_LAYOUTS = ("native", "marlin")

#: Sidecar file the converter writes next to the converted shards, recording
#: the stored expert layout. A converted_ckpt WITHOUT it is a legacy task-#53
#: marlin conversion (every pre-sidecar K3 conversion was marlin).
#: No .json suffix: the C++ Parameter_Server.Init parses every *.json in
#: the converted directory as shard metadata and hard-fails on anything
#: else (verified: marker-check9, json.exception.type_error.302).
EXPERT_WEIGHT_LAYOUT_SIDECAR = "expert_weight_layout.sidecar"


def write_expert_layout_sidecar(converted_dir, layout):
    """Record ``layout`` in the converted directory (atomic rename)."""
    import json
    import os
    if layout not in EXPERT_WEIGHT_LAYOUTS:
        raise ValueError(f"unknown expert weight layout {layout!r}")
    payload = {
        "layout": layout,
        # Native stores w2 (down proj) transposed so a TP slice along the
        # intermediate dim is host-contiguous for every projection.
        "w2_transposed": layout == "native",
        "version": 1,
    }
    path = os.path.join(converted_dir, EXPERT_WEIGHT_LAYOUT_SIDECAR)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, path)
    return path


def read_expert_layout_sidecar(converted_dir):
    """The stored layout of a converted directory; missing = legacy marlin."""
    import json
    import os
    path = os.path.join(converted_dir, EXPERT_WEIGHT_LAYOUT_SIDECAR)
    if not os.path.isfile(path):
        return "marlin"
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    layout = payload.get("layout")
    if layout not in EXPERT_WEIGHT_LAYOUTS:
        raise ValueError(
            f"{path}: unknown expert weight layout {layout!r} "
            f"(known: {EXPERT_WEIGHT_LAYOUTS})")
    return layout


def resolve_moe_decode_impl(requested, device_facts):
    """Resolve the default by device family and validate explicit native decode."""
    if requested is not None and requested != "":
        if str(requested).strip().lower() == "bg_sm100" and not device_facts_are_blackwell(device_facts):
            raise ValueError("bg_sm100 requires SM100 or SM103 device facts")
        return requested
    return "flashinfer_trtllm" if device_facts_are_blackwell(device_facts) else "marlin"


def _family_is_blackwell(family):
    from batchgen.hardware.machine_family import MachineFamily
    return family is not None and family in (
        MachineFamily.B200, MachineFamily.B300, MachineFamily.GB300,
    )


def device_facts_are_blackwell(device_facts):
    """Whether ``device_facts`` classify to a Blackwell machine family."""
    if device_facts is None:
        return False
    from batchgen.hardware.machine_family import classify_machine_family
    return _family_is_blackwell(classify_machine_family(device_facts))


def resolve_expert_weight_layout(requested, *, decode_impl, blackwell):
    """Resolve ``--expert-weight-layout`` to a stored layout name.

    The layout is a property of the module's serving kernel backends:
    marlin layout exists only where a marlin kernel backend
    consumes it. The resident decode implementation is the single
    determinant — the prefill marlin kernel is a Hopper-only debug knob and
    Hopper already resolves to marlin through its decode impl, while on
    Blackwell no marlin kernel may appear in the model forward at all.

    ``requested`` is the launch value (``auto``/``native``/``marlin``;
    None/"" count as auto). ``decode_impl`` must already be resolved (never
    the None sentinel). Mismatches are refused by name, never silently
    repacked at runtime.
    """
    choice = (requested or "auto").strip().lower()
    if choice not in ("auto",) + EXPERT_WEIGHT_LAYOUTS:
        raise ValueError(
            f"expert_weight_layout must be one of auto/native/marlin, got "
            f"{requested!r}")
    if choice == "auto":
        return "marlin" if decode_impl == "marlin" else "native"
    if choice == "marlin" and blackwell:
        raise ValueError(
            "expert_weight_layout=marlin on a Blackwell family: the model "
            "forward runs no marlin kernels there, so a "
            "marlin store has no consumer. Use native (or auto).")
    if choice == "native" and decode_impl == "marlin":
        raise ValueError(
            "expert_weight_layout=native with the marlin decode impl: the "
            "offline-marlin contract (task #53) serves marlin kernels from "
            "a marlin store; runtime repack is not a serving path. Use "
            "marlin (or auto).")
    if choice == "marlin" and decode_impl != "marlin":
        raise ValueError(
            f"expert_weight_layout=marlin with the {decode_impl} decode impl: "
            "the shuffled shard build consumes the native layout by pure "
            "byte movement; a marlin store would reintroduce the "
            "dequant->requant detour. Use native (or auto).")
    return choice


PACKED_SUFFIX = ".weight_packed"
SCALE_SUFFIX = ".weight_scale"
#: Checkpoint names: w1 = gate, w3 = up, w2 = down.
ROUTED_EXPERT_PROJECTIONS = ("w1", "w3", "w2")

#: The six checkpoint patterns the released `quantization_config["ignore"]`
#: declares NOT quantized.  This is the checkpoint stating, in its own words,
#: which modules are BF16 — the same question ``module_shapes`` answers, and the
#: only free evidence for it.  Pinned to EXACT equality in both directions:
#: an entry REMOVED means a module became MXFP4 while we still declare it BF16
#: (attention, shared experts, lm_head); an entry ADDED means a module became
#: BF16 while we may still declare it uint8.  If a future revision only adds a
#: module already declared BF16, add it here after checking `module_shapes`.
#: NOTE the converse does NOT hold: `block_sparse_moe.gate` and
#: `routed_expert_{down,up}_proj` are absent from this list yet ship BF16
#: (verified from the shard headers), so "not ignored" does not imply packed.
K3_EXPECTED_QUANT_IGNORE = frozenset({
    "re:.*self_attn.*",
    "re:.*shared_experts.*",
    r"re:.*mlp\.(gate|up|gate_up|down)_proj.*",
    "re:.*lm_head.*",
    "re:.*vision_tower.*",
    "re:.*mm_projector.*",
})

#: Kimi-K3.1's list is K3's plus two patterns, and nothing else in the whole
#: ``quantization_config`` differs (verified against both released configs).
#: Both additions name modules the K3 checkpoint ALREADY ships as BF16 —
#: ``block_sparse_moe.gate.weight`` [896, 7168], ``routed_expert_down_proj``
#: [3584, 7168] and ``routed_expert_up_proj`` [7168, 3584] are declared BF16
#: skeleton tensors in ``tensor_map._SKELETON_PER_MOE_LAYER`` and measured BF16
#: in the K3 shard headers.  So K3.1 only states explicitly what K3's list left
#: implicit: no module moves between the packed and the BF16 partition, and NO
#: ``module_shapes`` entry is re-derived.
#:
#: The indexer needs no entry of its own: ``re:.*self_attn.*`` already covers
#: ``self_attn.indexer.*``, which is why the five indexer tensors ship BF16.
K31_EXPECTED_QUANT_IGNORE = K3_EXPECTED_QUANT_IGNORE | {
    r"re:.*block_sparse_moe\.gate$",
    r"re:.*block_sparse_moe\.routed_expert_(up|down)_proj.*",
}

#: Which pin a config is held to.  A ``model_type`` outside this table is held
#: to the K3 pin (the historical behaviour of every caller): the check stays
#: exact either way, and a mismatch names both sets.
_EXPECTED_QUANT_IGNORE_BY_MODEL_TYPE = {
    "kimi_k3": K3_EXPECTED_QUANT_IGNORE,
    "kimi_k31": K31_EXPECTED_QUANT_IGNORE,
}

# Which nibble of a packed byte holds the LOWER K index.  UNVERIFIED — this is
# an ASSUMPTION carried in code so it is reviewable, not a measured constant.
# "lo_first" is what every existing BatchGen consumer assumes
# (``batchgen/ops/quantization/mxfp4.py:61`` and
# ``batchgen/ops/moe/mxfp4_grouped_gemm.py:591``).  A wrong value swaps adjacent K
# pairs in every expert weight in the model: plausible weights, a different
# model, invisible to every per-group statistic AND to the packed-expert HF
# oracle (which shares this decode by construction, PREFILL_PLAN.md:263).
#
# EVIDENCE — see batchgen_design/model_support/kimi_k3/NIBBLE_ORDER.md:
#   N0 writer source ......... <pin: package@version, file:line>     UNFILLED
#   N1 group-max-code check .. <pin: N groups, % max magnitude in {4, 6}> UNFILLED
#   N2 latent-channel pairing  <pin: rho_lo, rho_hi, null spread>    UNFILLED
# Nothing reads this yet.  The dequant consumer MUST NOT be written against it
# until N0-N2 are filled in; re-run all three before editing the value.
K3_MXFP4_NIBBLE_ORDER_ASSUMED = "lo_first"


def routed_expert_tensor_names() -> List[str]:
    """The six ``tensor_key``s of one routed-expert module.

    Order is for human reading only (packed next to its scale).  It has no
    runtime effect: the H2D producer iterates
    ``Weights_Storage::get_module_weights_storage``, which returns a
    ``std::unordered_map`` (``Weights_Storage.h:70``), so the copy order inside
    a module is hash order.
    """
    names: List[str] = []
    for projection in ROUTED_EXPERT_PROJECTIONS:
        names.append(projection + PACKED_SUFFIX)
        names.append(projection + SCALE_SUFFIX)
    return names


def _packed_scale_shapes(n_out: int, k_in: int):
    if k_in % MXFP4_GROUP_SIZE != 0:
        raise K3QuantContractError(
            f"K={k_in} is not a multiple of group_size={MXFP4_GROUP_SIZE}. "
            "K3 ships no padded K; a padded K needs a different kernel."
        )
    return ([n_out, k_in // MXFP4_PACK_FACTOR],
            [n_out, k_in // MXFP4_GROUP_SIZE])


def routed_expert_module_shapes(moe_intermediate_size: int,
                                routed_expert_hidden_size: int
                                ) -> Dict[str, List[int]]:
    """``module_shapes["routed_expert"]`` for K3.

    K3 experts live in the MoE LATENT space (``routed_expert_hidden_size`` 3584),
    not hidden (7168) — ``routed_expert_{down,up}_proj`` sit on the token stream
    outside dispatch.  With F=3072, L=3584 this yields the checkpoint's shapes
    exactly: w1/w3 [3072,1792]+[3072,112], w2 [3584,1536]+[3584,96].
    """
    ffn = int(moe_intermediate_size)
    latent = int(routed_expert_hidden_size)
    gate_up_packed, gate_up_scale = _packed_scale_shapes(ffn, latent)
    down_packed, down_scale = _packed_scale_shapes(latent, ffn)
    return {
        "w1" + PACKED_SUFFIX: gate_up_packed,
        "w1" + SCALE_SUFFIX: gate_up_scale,
        "w3" + PACKED_SUFFIX: gate_up_packed,
        "w3" + SCALE_SUFFIX: gate_up_scale,
        "w2" + PACKED_SUFFIX: down_packed,
        "w2" + SCALE_SUFFIX: down_scale,
    }


#: Ring slot tensors of a TENSOR-PARALLEL streamed prefill: one rank's slice of
#: one expert in the kernel's shuffled operand layout (gate/up interleaved, down
#: in kernel orientation), copied from the store by the engine's copy plan.
ROUTED_EXPERT_TP_OPERANDS = (
    "gemm1.packed", "gemm1.scale", "gemm2.packed", "gemm2.scale",
)


def routed_expert_tp_module_shapes(moe_intermediate_size: int,
                                   routed_expert_hidden_size: int,
                                   tp_size: int) -> Dict[str, List[int]]:
    """``module_shapes["routed_expert"]`` for a tensor-parallel streamed
    prefill: per expert, this rank's 1/tp slice of the intermediate dimension
    (n = F/tp) as the four fused-kernel operands. Bytes per slot are exactly
    1/tp of the checkpoint expert (``routed_expert_module_shapes``)."""
    ffn = int(moe_intermediate_size)
    latent = int(routed_expert_hidden_size)
    tp = int(tp_size)
    if tp <= 0 or ffn % tp or (ffn // tp) % MXFP4_GROUP_SIZE:
        raise K3QuantContractError(
            f"F={ffn} does not split into {tp} slices of whole "
            f"{MXFP4_GROUP_SIZE}-element scale groups")
    n = ffn // tp
    return {
        "gemm1.packed": [2 * n, latent // MXFP4_PACK_FACTOR],
        "gemm1.scale": [2 * n * (latent // MXFP4_GROUP_SIZE)],
        "gemm2.packed": [latent, n // MXFP4_PACK_FACTOR],
        "gemm2.scale": [latent * (n // MXFP4_GROUP_SIZE)],
    }


def routed_expert_tp_tensor_dtypes() -> Dict[str, torch.dtype]:
    """Every tensor-parallel operand slot is uint8, like the checkpoint's."""
    return {name: torch.uint8 for name in ROUTED_EXPERT_TP_OPERANDS}


def routed_expert_tensor_dtypes() -> Dict[str, torch.dtype]:
    """Every K3 routed-expert tensor is uint8 — packed AND E8M0 scale alike.

    Declared per tensor rather than left to the ``weight_dtypes`` fallback
    (``GPU_Weight_Buffer.cpp:59-82``) because an unresolved dtype string silently
    becomes fp8 at ``Weights_Storage.cpp:233-239``.
    """
    return {name: MXFP4_DTYPE for name in routed_expert_tensor_names()}


# --------------------------------------------------------------------------- #
#  Validation — every unsupported declaration hard-fails                        #
# --------------------------------------------------------------------------- #

def validate_quantization_config(quantization_config: Optional[Dict[str, Any]],
                                 model_type: Optional[str] = "kimi_k3",
                                 ) -> Dict[str, Any]:
    """Reject every quantization declaration this load path does not implement.

    Takes the flattened ``KimiLinearConfig.quantization_config``.  ``None`` is an
    error, not "unquantized": K3 nests the block under ``text_config``, so a
    config read from the top level of ``config.json`` arrives here empty and
    would otherwise load 1.45 TB of packed nibbles as if they were weights.

    ``model_type`` selects the ``ignore``-list pin
    (:data:`_EXPECTED_QUANT_IGNORE_BY_MODEL_TYPE`); K3.1's list is K3's plus
    two redundant restatements.  Everything else in the block is identical
    between the two checkpoints and is checked identically.
    """
    if quantization_config is None:
        raise K3QuantContractError(
            "quantization_config is None. K3 NESTS it at "
            "config['text_config']['quantization_config'] "
            "(configuration_kimi_k3.py:282-283 hoists it only at HF runtime); "
            "build the config with KimiLinearConfig.from_json, which flattens "
            "text_config. Refusing to load K3 as an unquantized model."
        )

    method = quantization_config.get("quant_method")
    if method != MXFP4_QUANT_METHOD:
        raise K3QuantContractError(
            f"quant_method={method!r}, expected {MXFP4_QUANT_METHOD!r}."
        )

    groups = quantization_config.get("config_groups") or {}
    if not groups:
        raise K3QuantContractError(
            "quantization_config has no config_groups; nothing declares the "
            "weight format."
        )

    for group_name, group in groups.items():
        fmt = group.get("format") or quantization_config.get("format") or ""
        if MXFP4_FORMAT_SUBSTR not in str(fmt):
            raise K3QuantContractError(
                f"config_group {group_name!r}: format={fmt!r} does not contain "
                f"{MXFP4_FORMAT_SUBSTR!r}."
            )
        if group.get("input_activations") is not None:
            raise K3QuantContractError(
                f"config_group {group_name!r} declares input_activations. K3 "
                "prefill is weight-only W4A16 with BF16 activations; the fused "
                "MXFP4 GEMM takes a BF16 A-operand and there is no activation-"
                "quant path (PREFILL_PLAN.md §0.1c)."
            )
        weights = group.get("weights") or {}
        expectations = (
            ("group_size", MXFP4_GROUP_SIZE),
            ("num_bits", 4),
            ("type", "float"),
            ("symmetric", True),
            ("strategy", "group"),
            ("scale_dtype", "torch.uint8"),
            ("dynamic", False),
        )
        for field_name, expected in expectations:
            got = weights.get(field_name)
            if got != expected:
                raise K3QuantContractError(
                    f"config_group {group_name!r}: weights.{field_name}={got!r}, "
                    f"expected {expected!r}."
                )
        for field_name in ("actorder", "block_structure"):
            if weights.get(field_name) is not None:
                raise K3QuantContractError(
                    f"config_group {group_name!r}: weights.{field_name}="
                    f"{weights.get(field_name)!r}; permuted/blocked layouts are "
                    "not implemented."
                )

    status = quantization_config.get("quantization_status")
    if status != "compressed":
        raise K3QuantContractError(
            f"quantization_status={status!r}, expected 'compressed'. Any other "
            "status ('frozen', 'calibration') means the shipped tensors are not "
            "the packed form this load path streams."
        )

    expected_ignore = _EXPECTED_QUANT_IGNORE_BY_MODEL_TYPE.get(
        model_type, K3_EXPECTED_QUANT_IGNORE)
    ignored = frozenset(quantization_config.get("ignore") or ())
    if ignored != expected_ignore:
        raise K3QuantContractError(
            "quantization_config['ignore'] changed for model_type="
            f"{model_type!r}: missing={sorted(expected_ignore - ignored)}, "
            f"added={sorted(ignored - expected_ignore)}. This list is "
            "the checkpoint's own statement of which modules are NOT MXFP4, and "
            "module_shapes declares attention / shared experts / lm_head / the "
            "dense MLP as BF16 on the strength of it. Re-derive the affected "
            "module_shapes entries before updating the pin for this model_type "
            "(K3_EXPECTED_QUANT_IGNORE / K31_EXPECTED_QUANT_IGNORE)."
        )
    return quantization_config


def validate_routed_expert_slot(module_key: str,
                                weights: Dict[str, torch.Tensor],
                                expected_shapes: Dict[str, Sequence[int]]
                                ) -> None:
    """Validate one GPU ring slot before it is handed to the GEMM.

    Catches, in order: name-set drift, dtype drift, shape drift and a broken
    packed/scale pairing.  Cheap (six metadata reads, no device sync) and it is
    the last line before the kernel reads the pointers.
    """
    got, want = set(weights), set(expected_shapes)
    if got != want:
        raise K3QuantContractError(
            f"{module_key}: slot tensors {sorted(got)} != declared "
            f"module_shapes {sorted(want)} (missing={sorted(want - got)}, "
            f"extra={sorted(got - want)})."
        )
    for name, tensor in weights.items():
        if tensor.dtype is not MXFP4_DTYPE:
            raise K3QuantContractError(
                f"{module_key}.{name}: dtype={tensor.dtype}, expected uint8."
            )
        if list(tensor.shape) != [int(s) for s in expected_shapes[name]]:
            raise K3QuantContractError(
                f"{module_key}.{name}: shape={list(tensor.shape)}, expected "
                f"{[int(s) for s in expected_shapes[name]]}."
            )
        if not tensor.is_contiguous():
            raise K3QuantContractError(
                f"{module_key}.{name}: non-contiguous slot tensor; the grouped "
                "GEMM takes strides from a reference tensor and assumes every "
                "expert has an identical layout."
            )
    if set(expected_shapes) == set(ROUTED_EXPERT_TP_OPERANDS):
        # Tensor-parallel operand slots: each flat scale blob holds one E8M0
        # byte per 32 elements of its packed operand.
        for prefix in ("gemm1", "gemm2"):
            packed = weights[prefix + ".packed"]
            scale = weights[prefix + ".scale"]
            want = packed.shape[0] * packed.shape[1] * MXFP4_PACK_FACTOR // MXFP4_GROUP_SIZE
            if scale.numel() != want:
                raise K3QuantContractError(
                    f"{module_key}.{prefix}: scale holds {scale.numel()} B, "
                    f"its packed operand needs {want}."
                )
        return
    for projection in ROUTED_EXPERT_PROJECTIONS:
        packed = weights[projection + PACKED_SUFFIX]
        scale = weights[projection + SCALE_SUFFIX]
        if packed.shape[0] != scale.shape[0]:
            raise K3QuantContractError(
                f"{module_key}.{projection}: N mismatch — packed "
                f"{packed.shape[0]} vs scale {scale.shape[0]}."
            )
        k_from_packed = packed.shape[1] * MXFP4_PACK_FACTOR
        k_from_scale = scale.shape[1] * MXFP4_GROUP_SIZE
        if k_from_packed != k_from_scale:
            raise K3QuantContractError(
                f"{module_key}.{projection}: K disagreement — packed implies "
                f"{k_from_packed}, scale implies {k_from_scale}."
            )
