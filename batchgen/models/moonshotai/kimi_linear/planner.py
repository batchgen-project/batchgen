# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
#  you may not use this file except in compliance with the license.             #
#  see the license at                                                           #
#                                                                               #
#                  http://www.apache.org/licenses/license-2.0                   #
# ---------------------------------------------------------------------------- #

"""Kimi-Linear specific planner for BatchGen configuration."""

from math import floor

import torch

from batchgen.hardware.machine_family import (
    DeviceFacts,
    MachineFamily,
    classify_machine_family,
)
from batchgen.models.moonshotai.kimi_linear.machine_profile import (
    K3_PROFILE_ATTENTION_GROUP_SIZE,
    K3_GEOMETRY,
    streamed_prefill_workspace_bytes,
    KL48_PREFIX_POOL_WORKSPACE_BYTES,
    K3EngineProfile,
    dcp_query_weight_bytes,
    k3_engine_profile,
    solve_kda_user_slots,
)
from batchgen.planner.base_planner import BasePlanner

from .kv_layout import (
    primary_kv_layout,
    resolve_primary_kv_dtype,
)


# Plan values of the machine-independent topologies (attention TP group size
# other than 8): nothing on them depends on the machine, so they need no
# profile row. K3 keeps the four-slot plan and the H20-validated prefill
# bounds there; the 48B keeps its single-shard defaults.
_K3_NON_TP8_KDA_USER_SLOTS = 4
_K3_NON_TP8_HEAD_PARALLEL_PREFILL_TOKEN_CAP = 16_384
_KIMI_DEFAULT_PREFILL_TOKEN_CAP = 262_144
_KIMI_DEFAULT_PREFILL_COLLECTIVE_STRIPE_THRESHOLD_ROWS = 32_768
_KIMI_DEFAULT_PREFILL_GROUPED_CHUNK_ROWS = 2_048
# KDA state slots held back from admission for pooled prefix segments: each
# segment row holds one slot for its wave, and a wave that admits the full
# sequence cap would otherwise leave none and decline the pool; a wave needing
# more segments takes the unpooled path.
_K3_PREFIX_SEGMENT_STATE_SLOTS = 16
# Candidate per-node decode graph buckets; a plan takes those at or below its
# admission cap plus the cap itself. The 24 bucket avoids padding a 17--24 row
# TP8 group to 32 (ceil(24/8)=3 vs ceil(32/8)=4 rows/rank once the grouped MoE
# joins capture); 320 halves the padding between 256 and a cap above it.
_DECODE_GRAPH_BUCKET_CANDIDATES = (
    1, 2, 4, 8, 16, 24, 32, 64, 96, 128, 160, 192, 256, 320, 360,
    400, 432, 464, 480, 512,
)


def k3_deepep_low_latency(*, sharded_latent: bool, enable_deepep: bool = False) -> bool:
    """DeepEP LL replaces the 16-rank NCCL gather + reduce_scatter of the
    resident-EP decode graph (slice 3). ``enable_deepep`` is the server
    ``--enable-deepep`` flag: False (default) uses the NCCL path (the
    SGLang-baseline-equivalent exchange); True requires the DeepEP low-latency
    exchange and raises when the sharded-latent gate (TP8 profile) or the K3
    DeepEP build is unavailable (no silent NCCL fallback). The graph build
    fails fast if the exchange cannot be constructed."""
    if not enable_deepep:
        return False
    from batchgen.ops.moe.deepep_ll import deepep_available
    if not (sharded_latent and deepep_available()):
        raise RuntimeError(
            "--enable-deepep requires the TP-sharded latent (TP8 profile) and the "
            "K3 DeepEP build on PYTHONPATH (deep_ep/K3_BUILD marker)")
    return True


RETIRED_ATTENTION_GROUP_ENV = "BATCHGEN_KIMI_ATTENTION_GROUP_SIZE"


def requested_attention_group_size(*, prefill_tp, decode_tp, environ) -> int:
    """Resolve decode TP. Only DP prefill with TP8 decode may differ."""
    if RETIRED_ATTENTION_GROUP_ENV in environ:
        raise ValueError(
            f"{RETIRED_ATTENTION_GROUP_ENV} is retired; pass "
            "--decode-attention-tp N and unset the variable"
        )
    if prefill_tp is not None and decode_tp is not None and (
        int(prefill_tp) != int(decode_tp) and (int(prefill_tp), int(decode_tp)) != (1, 8)
    ):
        raise ValueError(
            f"--prefill-attention-tp {prefill_tp} and --decode-attention-tp "
            f"{decode_tp} differ: only DP prefill with TP8 decode is implemented"
        )
    requested = decode_tp if decode_tp is not None else prefill_tp
    size = 1 if requested is None else int(requested)
    if size < 1:
        raise ValueError(f"the attention group size must be positive, got {size}")
    return size


PREFILL_MOE_MODES = ("streamed", "resident_ep", "streamed_sp8", "streamed_tp")


def dcp_replicate_q_proj(model_type, decode_attention) -> bool:
    """Whether the resolved decode layout needs all DSA query heads on this rank."""
    from batchgen.contracts.parallel_declaration import KV_CONTEXT_PARALLEL

    return (
        model_type == "kimi_k31"
        and decode_attention.kv_shard == KV_CONTEXT_PARALLEL
        and decode_attention.group_size == K3_PROFILE_ATTENTION_GROUP_SIZE
    )


def plans_latent_tp_sharding(*, is_k3: bool, module_batching_config, attention_group_size: int) -> bool:
    """Whether the LatentMoE projections are TP-sharded on this deployment: a
    function of the planner flag and the attention group size only, so the
    prefill mode is known before any model is built."""
    return bool(
        is_k3
        and getattr(module_batching_config, "k3_shard_latent_projections", False)
        and int(attention_group_size) > 1
    )


def validated_prefill_moe_mode(
    mode, *, is_k3: bool, latent_tp_planned: bool,
    distributed_weight_sharded: bool, resident_shard_built: bool,
) -> str:
    """Normalize ``mode`` and refuse one this topology cannot run."""
    value = str(mode or "streamed").strip().lower()
    if value not in PREFILL_MOE_MODES:
        raise ValueError(
            "prefill MoE mode must be 'streamed', 'resident_ep', "
            "'streamed_sp8' or 'streamed_tp', "
            f"got {mode!r}"
        )
    if value in {"resident_ep", "streamed_sp8", "streamed_tp"} and not is_k3:
        raise ValueError(
            f"{value} prefill is implemented only for Kimi-K3"
        )
    if value == "streamed" and latent_tp_planned:
        # The streamed path would hand each rank's latent column slice to
        # full-width experts (activation contract violation 93 layers in).
        raise ValueError(
            "prefill MoE mode 'streamed' needs unsharded LatentMoE "
            "projections; with TP-sharded projections use 'streamed_sp8' "
            "or 'resident_ep'"
        )
    if distributed_weight_sharded and value == "streamed_tp":
        # Every rank streams a window of EVERY expert: there is no per-rank
        # ingress shard for the distributed store to serve.
        raise ValueError(
            "a tensor-parallel streamed prefill MoE reads every expert on "
            "every rank and is not wired for distributed K3 host weights"
        )
    if (
        distributed_weight_sharded
        and value != "streamed_sp8"
        and not (value == "resident_ep" and resident_shard_built)
    ):
        # resident_ep is legal once the shard exists: it was built from
        # this node's ingress store and the resident layer never requests
        # an expert by name, so no cross-shard fetch can happen.
        raise ValueError(
            "distributed K3 host weights require prefill MoE mode "
            "'streamed_sp8' (the legacy replicated path would request "
            "experts outside this worker's ingress shard); 'resident_ep' "
            "is accepted only after the resident EP shard has been built"
        )
    return value


# What --prefill-moe-mode accepts. The group the streamed experts are
# partitioned over is its own launch parameter (--prefill-moe-ep).
LAUNCH_PREFILL_MOE_MODES = ("streamed", "resident_ep")
RETIRED_PREFILL_MOE_MODE = "streamed_sp8"
STREAMED_EXPERT_GROUP_SIZE = 8


def refuse_retired_prefill_moe_mode(requested) -> None:
    """The launch value that named a group size inside a mode is retired."""
    if str(requested or "").strip().lower() == RETIRED_PREFILL_MOE_MODE:
        raise ValueError(
            f"--prefill-moe-mode {RETIRED_PREFILL_MOE_MODE} is retired: the "
            "expert group is its own parameter; pass --prefill-moe-mode "
            f"streamed --prefill-moe-ep {STREAMED_EXPERT_GROUP_SIZE}"
        )


def server_prefill_moe_mode(
    *, requested, is_k3: bool, latent_tp_planned: bool,
    distributed_weight_sharded: bool, stream_all_modules: bool,
    attention_group_size: int, requested_ep=None, requested_tp=None,
    prefill_attention_group_size: int | None = None,
) -> str:
    """The prefill MoE execution path, fixed for the server's lifetime.

    The launch gives a mode (``--prefill-moe-mode streamed | resident_ep``,
    default ``streamed``) and, for streamed experts, the group they are
    partitioned over (``--prefill-moe-ep``). The path is one of
    ``PREFILL_MOE_MODES``: ``streamed`` (every rank streams all routed
    experts), ``streamed_sp8`` (the ranks of one attention group each stream
    their share) or ``resident_ep``.

    Without ``--prefill-moe-ep`` the streamed group follows the weight
    topology: every rank streaming all experts feeds its full-width latent
    into full-width experts, which is only valid while the LatentMoE
    projections are unsharded and the host weights node-local; otherwise the
    experts are partitioned over the attention group. A request the topology
    cannot run is refused before any model is built.
    """
    refuse_retired_prefill_moe_mode(requested)
    if prefill_attention_group_size == 1 and attention_group_size == 8:
        if (not is_k3 or stream_all_modules or requested_tp is not None
                or requested not in (None, "streamed") or requested_ep not in (None, 8)):
            raise ValueError("DP prefill with TP8 decode requires K3 resident attention and ep8:streamed")
        return "streamed_sp8"
    if requested_tp is not None:
        return _streamed_tp_prefill_mode(
            requested=requested, requested_ep=requested_ep,
            requested_tp=requested_tp, is_k3=is_k3,
            distributed_weight_sharded=distributed_weight_sharded,
            stream_all_modules=stream_all_modules,
            attention_group_size=attention_group_size,
        )
    mode = "streamed" if requested is None else str(requested).strip().lower()
    if mode not in LAUNCH_PREFILL_MOE_MODES:
        raise ValueError(
            "--prefill-moe-mode must be 'streamed' or 'resident_ep', "
            f"got {requested!r}"
        )
    if mode == "resident_ep":
        validated_prefill_moe_mode(
            mode, is_k3=is_k3, latent_tp_planned=latent_tp_planned,
            distributed_weight_sharded=distributed_weight_sharded,
            resident_shard_built=True,
        )
        if stream_all_modules or int(attention_group_size) <= 1:
            raise ValueError(
                "--prefill-moe-mode resident_ep needs K3's resident TP "
                "attention layout (attention_group_size > 1, "
                "stream_all_modules off)"
            )
        return mode

    topology_needs_group = bool(distributed_weight_sharded or latent_tp_planned)
    if requested_ep is None:
        return "streamed_sp8" if topology_needs_group else "streamed"
    group = int(requested_ep)
    if group == 1:
        if latent_tp_planned:
            raise ValueError(
                "--prefill-moe-ep 1 (every rank streams all routed experts) "
                "needs unsharded LatentMoE projections; with TP-sharded "
                f"projections pass --prefill-moe-ep {STREAMED_EXPERT_GROUP_SIZE} "
                "or --prefill-moe-mode resident_ep"
            )
        if distributed_weight_sharded:
            raise ValueError(
                "--prefill-moe-ep 1 would request experts outside this "
                "worker's ingress shard: distributed K3 host weights require "
                f"--prefill-moe-ep {STREAMED_EXPERT_GROUP_SIZE}"
            )
        return "streamed"
    if group != STREAMED_EXPERT_GROUP_SIZE:
        raise ValueError(
            f"--prefill-moe-ep {group}: streamed prefill experts run "
            "replicated per rank (1) or partitioned over the "
            f"{STREAMED_EXPERT_GROUP_SIZE}-rank attention group"
        )
    if not is_k3:
        raise ValueError(
            f"--prefill-moe-ep {group} with streamed experts is implemented "
            "only for Kimi-K3"
        )
    if stream_all_modules or int(attention_group_size) != STREAMED_EXPERT_GROUP_SIZE:
        raise ValueError(
            f"--prefill-moe-ep {group} with streamed experts needs K3's "
            "resident TP8 attention layout (attention_group_size == 8, "
            "stream_all_modules off)"
        )
    return "streamed_sp8"


def server_decode_moe_mode(*, default: str, requested_tp, world_size: int) -> str:
    """The server's decode MoE mode: the planner default, or the
    tensor-parallel MoE when ``--decode-moe-tp`` asks for it.

    The tensor-parallel decode MoE is implemented over the whole world only
    (every rank holds every routed expert at a 1/world slice of the
    intermediate dimension), so any other width is refused by name here,
    before a layout exists. ``--decode-moe-ep`` needs nothing from the
    planner: the worker checks it against the resolved slot.
    """
    if requested_tp is None:
        return default
    if int(requested_tp) != int(world_size):
        raise ValueError(
            f"--decode-moe-tp {requested_tp}: the tensor-parallel decode MoE "
            f"is implemented over the whole world ({world_size} ranks) only"
        )
    return "resident_tp"


def _streamed_tp_prefill_mode(
    *, requested, requested_ep, requested_tp, is_k3: bool,
    distributed_weight_sharded: bool, stream_all_modules: bool,
    attention_group_size: int,
) -> str:
    """``--prefill-moe-tp``: every rank of the attention group streams a
    1/group window of every routed expert (the store's in-order windows, copied
    by the engine's copy plan) and the layer ends in the group reduce_scatter.
    Implemented for K3's resident TP8 attention only; anything else is refused
    by name before a layout exists."""
    if requested_ep is not None:
        raise ValueError(
            f"--prefill-moe-ep {requested_ep} and --prefill-moe-tp "
            f"{requested_tp} ask for two schemes of the prefill MoE; request one"
        )
    mode = "streamed" if requested is None else str(requested).strip().lower()
    if mode not in LAUNCH_PREFILL_MOE_MODES:
        raise ValueError(f"invalid --prefill-moe-mode {mode!r}")
    group = int(requested_tp)
    if group != STREAMED_EXPERT_GROUP_SIZE:
        raise ValueError(
            f"--prefill-moe-tp {group}: the tensor-parallel streamed prefill "
            f"MoE runs over the {STREAMED_EXPERT_GROUP_SIZE}-rank attention "
            "group only"
        )
    if not is_k3:
        raise ValueError(
            "a tensor-parallel streamed prefill MoE is implemented only for "
            "Kimi-K3"
        )
    if stream_all_modules or int(attention_group_size) != STREAMED_EXPERT_GROUP_SIZE:
        raise ValueError(
            f"--prefill-moe-tp {group} needs K3's resident TP8 attention "
            "layout (attention_group_size == 8, stream_all_modules off)"
        )
    if distributed_weight_sharded:
        raise ValueError(
            "a tensor-parallel streamed prefill MoE reads every expert on "
            "every rank and is not wired for distributed K3 host weights"
        )
    return "resident_tp" if mode == "resident_ep" else "streamed_tp"


# The family's MoE modes, as the one table both directions read: the layout
# builder below turns a mode into a ModuleParallelism, and
# ``decode_moe_mode_of_layout`` turns the resolved slot back into its mode name
# for the manager. One table, so the two can never disagree (K5: the layout is
# the only carrier of a scheme or width, and the mode name is a view of it).
MOE_MODE_SLOTS = {
    "streamed": ("dp", "streamed", None),
    "streamed_sp8": ("ep", "streamed", STREAMED_EXPERT_GROUP_SIZE),
    "streamed_tp": ("tp", "streamed", STREAMED_EXPERT_GROUP_SIZE),
    "resident_ep": ("ep", "resident", "world"),
    "resident_tp": ("tp", "resident", "world"),
}


def decode_moe_mode_of_layout(server_layout) -> str:
    """The decode MoE mode name of a resolved layout.

    The manager asks the LAYOUT what it runs, never a separate config string:
    a second carrier of the scheme is what K5 forbids. An unmapped slot raises
    instead of defaulting, so a new scheme cannot reach the manager unnamed.
    """
    moe = server_layout.decode.moe
    world = server_layout.decode.world_size
    for mode, (scheme, residency, group) in MOE_MODE_SLOTS.items():
        if moe.scheme != scheme or moe.residency != residency:
            continue
        expected = world if group == "world" else group
        if expected is None or moe.group_size == expected:
            return mode
    raise ValueError(
        "the resolved decode MoE slot "
        f"{moe.render()} over {world} ranks has no mode name in "
        f"{sorted(MOE_MODE_SLOTS)}"
    )


def kimi_linear_layout(
    *, world_size: int, attention_group_size: int, stream_all_modules: bool,
    prefill_moe_mode: str, decode_moe_mode: str,
    decode_context_parallel: bool = False, prefill_attention_group_size: int | None = None,
):
    """The family's layout for the given facts.

    Attention: head-parallel over the attention group when it is larger than
    one, plain DP otherwise; resident in decode always, and in prefill unless
    all modules are streamed. MoE: ``streamed`` runs every expert replicated
    per rank with the weights streamed from host; ``streamed_sp8`` partitions
    the routed experts over an expert group of ``STREAMED_EXPERT_GROUP_SIZE``
    ranks, streamed independently of the attention group;
    ``resident_ep`` partitions them over the world with the shard resident;
    ``resident_tp`` keeps every expert on every rank at a 1/world slice of the
    intermediate dimension, resident. An unknown mode fails by name.
    """
    from batchgen.contracts.parallel_declaration import (
        KV_CONTEXT_PARALLEL,
        KV_REPLICATED,
        ModuleParallelism,
        PHASE_DECODE,
        PHASE_PREFILL,
        ParallelDeclarationError,
        PhaseLayout,
        RESIDENCY_RESIDENT,
        RESIDENCY_STREAMED,
        SCHEME_DP,
        SCHEME_EP,
        SCHEME_TP,
        ServerLayout,
    )

    world_size = int(world_size)
    G = int(attention_group_size)
    scheme = SCHEME_TP if G > 1 else SCHEME_DP
    group = G if G > 1 else 1

    prefill_group = group if prefill_attention_group_size is None else prefill_attention_group_size
    if prefill_group != group and not (
        (prefill_group, group, world_size) == (1, 8, 8)
        and not stream_all_modules and prefill_moe_mode == "streamed_sp8"
        and decode_moe_mode in ("resident_ep", "resident_tp")
    ):
        raise ParallelDeclarationError(
            f"unsupported Kimi prefill/decode attention {prefill_group}/{group} "
            f"with {prefill_moe_mode} on {world_size} ranks"
        )

    def moe(mode: str, phase: str) -> ModuleParallelism:
        if mode == "streamed":
            return ModuleParallelism(SCHEME_DP, RESIDENCY_STREAMED)
        if mode == "streamed_sp8":
            # The expert group is its own quantity, not the attention group:
            # the one implemented streamed partition spans
            # STREAMED_EXPERT_GROUP_SIZE ranks.
            return ModuleParallelism(
                SCHEME_EP, RESIDENCY_STREAMED,
                group_size=STREAMED_EXPERT_GROUP_SIZE,
            )
        if mode == "streamed_tp":
            # Same group, every expert streamed at a 1/group intermediate
            # slice instead of whole experts of a 1/group partition.
            return ModuleParallelism(
                SCHEME_TP, RESIDENCY_STREAMED,
                group_size=STREAMED_EXPERT_GROUP_SIZE,
            )
        if mode == "resident_ep":
            return ModuleParallelism(
                SCHEME_EP, RESIDENCY_RESIDENT, group_size=world_size
            )
        if mode == "resident_tp":
            # Tensor-parallel MoE: every rank holds EVERY expert at a
            # 1/world slice of the intermediate dimension. Rows are gathered
            # and the partial sums reduce-scattered exactly as on the EP path;
            # only the shard differs. The scheme is the layout's, which is
            # what the implementation reads (K5: the layout is the only
            # carrier of a scheme or a width).
            return ModuleParallelism(
                SCHEME_TP, RESIDENCY_RESIDENT, group_size=world_size
            )
        raise ParallelDeclarationError(f"undeclarable {phase} MoE mode {mode!r}")

    return ServerLayout(
        prefill=PhaseLayout(
            PHASE_PREFILL,
            ModuleParallelism(
                SCHEME_TP if prefill_group > 1 else SCHEME_DP,
                RESIDENCY_STREAMED if stream_all_modules else RESIDENCY_RESIDENT,
                group_size=prefill_group,
            ),
            moe(prefill_moe_mode, "prefill"),
            world_size,
        ),
        decode=PhaseLayout(
            PHASE_DECODE,
            # Decode context parallel shards the decode KV over the attention
            # group (design v1 section 2); the vocabulary refuses it on a
            # one-rank group by name.
            ModuleParallelism(
                scheme, RESIDENCY_RESIDENT, group_size=group,
                kv_shard=(
                    KV_CONTEXT_PARALLEL if decode_context_parallel
                    else KV_REPLICATED
                ),
            ),
            moe(decode_moe_mode, "decode"),
            world_size,
        ),
    )


def prefill_moe_path(prefill_moe) -> str:
    """The prefill MoE execution path (``PREFILL_MOE_MODES``) of a planned
    layout's prefill MoE slot: the inverse of ``kimi_linear_layout``."""
    from batchgen.contracts.parallel_declaration import (
        ParallelDeclarationError,
        RESIDENCY_RESIDENT,
        RESIDENCY_STREAMED,
        SCHEME_DP,
        SCHEME_EP,
        SCHEME_TP,
    )

    key = (prefill_moe.scheme, prefill_moe.residency)
    if key == (SCHEME_DP, RESIDENCY_STREAMED):
        return "streamed"
    if key == (SCHEME_EP, RESIDENCY_STREAMED):
        return "streamed_sp8"
    if key == (SCHEME_TP, RESIDENCY_STREAMED):
        return "streamed_tp"
    if key in ((SCHEME_EP, RESIDENCY_RESIDENT), (SCHEME_TP, RESIDENCY_RESIDENT)):
        return "resident_ep"
    raise ParallelDeclarationError(
        f"Kimi-Linear has no prefill MoE path for {prefill_moe.render()}"
    )


def kimi_linear_server_layout(
    engine_config, world_size: int, *, is_k3: bool, attention_group_size: int,
    prefill_attention_group_size: int | None = None,
):
    """The server layout, resolved from the launch's attention group size and
    the planned config before the model manager is built. The layout is the
    only carrier of the group size: the manager reads it from here."""
    basic = engine_config.Basic_Config
    G = int(attention_group_size)
    stream_all = bool(getattr(basic, "stream_all_modules", False))
    distributed = bool(getattr(basic, "distributed_weight_sharded", False))
    latent_tp = plans_latent_tp_sharding(
        is_k3=is_k3,
        module_batching_config=engine_config.Module_Batching_Config,
        attention_group_size=G,
    )
    return kimi_linear_layout(
        world_size=world_size,
        attention_group_size=G,
        prefill_attention_group_size=prefill_attention_group_size,
        stream_all_modules=stream_all,
        prefill_moe_mode=server_prefill_moe_mode(
            requested=getattr(basic, "prefill_moe_mode", None),
            is_k3=is_k3,
            latent_tp_planned=latent_tp,
            distributed_weight_sharded=distributed,
            stream_all_modules=stream_all,
            attention_group_size=G,
            prefill_attention_group_size=prefill_attention_group_size,
            requested_ep=getattr(basic, "prefill_moe_ep", None),
            requested_tp=getattr(basic, "prefill_moe_tp", None),
        ),
        decode_moe_mode=server_decode_moe_mode(
            default=getattr(engine_config.EP_Config, "decode_moe_mode", "resident_ep"),
            requested_tp=getattr(basic, "decode_moe_tp", None),
            world_size=world_size,
        ),
        decode_context_parallel=bool(getattr(basic, "decode_attention_cp", False)),
    )


def check_decode_moe_layout_runnable(server_layout, *, is_k3: bool, decode_impl: str):
    """Refuse, by name, a resolved decode MoE slot this build cannot run.

    Keyed on the LAYOUT, not on a launch flag (K5): the tensor-parallel decode
    MoE needs the native FP4 implementation, because the marlin stage-1 kernel
    requires its N dimension to be a multiple of 256 and the 1/world
    intermediate slice is not; and it is wired for the K3 branch only.
    """
    from batchgen.ops.moe.fused_moe_mxfp4_flashinfer import (
        assert_fused_decode_supported,
        is_shuffled_native_fp4_impl,
    )

    shuffled = is_shuffled_native_fp4_impl(decode_impl)
    p = server_layout.prefill
    if (p.moe.scheme, p.moe.residency) == ("tp", "resident"):
        if not is_k3 or not shuffled or p.world_size != STREAMED_EXPERT_GROUP_SIZE:
            raise ValueError("resident TP8 prefill requires K3 native FP4 on eight ranks")
    if shuffled:
        assert_fused_decode_supported(
            decode_impl=decode_impl,
            compact_dispatch=prefill_moe_path(server_layout.prefill.moe) == "resident_ep",
        )
    if decode_moe_mode_of_layout(server_layout) != "resident_tp":
        return
    if not is_k3:
        raise ValueError(
            "a tensor-parallel decode MoE is wired for the K3 branch only; "
            "this plan is not K3"
        )
    if not shuffled:
        raise ValueError(
            "a tensor-parallel decode MoE requires the native FP4 decode "
            f"implementation; this launch resolved {decode_impl!r} (the marlin "
            "stage-1 kernel needs its N dimension to be a multiple of 256, and "
            "the 1/world intermediate slice is not)"
        )


# Minimum baseline DP8 prefill KDA slots: 47 sequence rows and 16 prefix
# segments, plus the allocator's null row. The planner solves the exact K3
# HBM-funded slot count above this floor in ``_resolve_dp8_prefill``.
K31_DP8_KDA_SLOTS = 63
_GIB = 1 << 30
_K31_INDEXER_BYTES = 2 * (4096 * 1536 + (128 + 32) * K3_GEOMETRY.hidden_size + 2 * 128)


def k31_dp8_kda_slot_bytes() -> int:
    """Exact per-rank HBM bytes of one DP8 (96-head) KDA state slot."""
    return 8 * K3_GEOMETRY.kda_null_slot_bytes + 8


def k31_dp8_prefix_pool_reserve_bytes(
    chunk_tokens: int,
    *,
    page_tokens: int = 64,
) -> int:
    """Exact per-rank HBM reserve for the K3.1 DP8 in-wave prefix pool.

    ``PrefillEngine`` caps the pooled chunk at
    ``((total_pages - len(prompts)) // 2) * page_tokens`` so half the pool
    holds the active chunk's private tails and half holds pooled shared
    segments. Preserving ``2 * (chunk_tokens // page_tokens)`` K3.1 BF16
    MLA+indexer pool pages prevents extra DP8 KDA slots from shrinking the
    prefix pool below one full prefill chunk and disabling 64K prefix sharing.
    """
    chunk = int(chunk_tokens)
    page = int(page_tokens)
    if chunk < 0:
        raise ValueError(f"chunk_tokens must be non-negative, got {chunk_tokens!r}")
    if page <= 0:
        raise ValueError(f"page_tokens must be positive, got {page_tokens!r}")
    if chunk == 0:
        return 0
    # 24 MLA layers x page_tokens x (576 KV latent+RoPE + 128 DSA indexer) x 2B BF16
    pool_page_bytes = K3_GEOMETRY.mla_layers * page * (576 + 128) * 2
    chunk_pages = (chunk + page - 1) // page
    return 2 * chunk_pages * pool_page_bytes


def k31_dp8_prefill_weight_bytes() -> int:
    """Full prefill slabs. Fused KDA projections alias their individual views."""
    h = K3_GEOMETRY.hidden_size
    width = 96 * 128
    kda = 2 * (5 * width * h + 128 * h + width * 128 + 96 * h)
    kda += 4 * (3 * width * 4 + 128 + width + 128)
    mla = 2 * ((1536 + 576) * h + 1536 + 512 + 96 * 192 * 1536
               + 2 * width * 512 + 2 * width * h)
    shared_and_latent = 2 * h * (3 * 6144 + 2 * 3584)
    # The skeleton loader TP-shards the first dense MLP too.
    vocab_and_dense = 2 * h * (2 * 163840 + 3 * 33792)
    return 69 * kda + 24 * (mla + _K31_INDEXER_BYTES) + 92 * shared_and_latent + vocab_and_dense


def k31_dp8_prefill_bytes(
    decode_slots: int,
    workspace: int,
    budget,
    *,
    dp8_kda_slots: int = K31_DP8_KDA_SLOTS,
) -> int:
    """Per-rank peak plan based on the measured decode base with EP unmapped."""
    g = K3_GEOMETRY
    slots = int(dp8_kda_slots)
    if slots < 1:
        raise ValueError(f"dp8_kda_slots must be positive, got {dp8_kda_slots!r}")
    pinned = round((budget.non_slot_base_gib + budget.graph_reserve_gib) * _GIB)
    pinned -= g.resident_shard_bytes(8)
    # The B300 single-node profile measured dense K3 before DSA.
    pinned += g.mla_layers * _K31_INDEXER_BYTES
    pinned += decode_slots * g.kda_indexed_slot_bytes + g.kda_null_slot_bytes
    state = (slots + 1) * 8 * g.kda_null_slot_bytes + 8 * slots
    # Two engine layers plus SP8 local and compute shards.
    return (pinned + k31_dp8_prefill_weight_bytes() + state
            + 4 * g.stream_bytes_per_layer() + workspace)


def solve_k31_dp8_kda_slots(
    decode_slots: int,
    workspace: int,
    budget,
    *,
    extra_reserved_bytes: int = 0,
    prefix_pool_reserve_bytes: int = 0,
    min_slots: int = K31_DP8_KDA_SLOTS,
) -> int:
    """Exact K3-funded DP8 prefill KDA slots from remaining prefill HBM headroom.

    Runs after decode ``decode_slots``, prefill forward ``workspace`` (including
    the wide MoE overlap ring), and any persistent transport reserve are
    settled, so raising DP8 prefill sequence capacity never reduces decode
    ``device_kv_pages`` or prefill activation headroom.

    ``prefix_pool_reserve_bytes`` is held back from expansion above
    ``min_slots`` so extra DP8 KDA slots never cannibalize the in-wave prefix
    pool's HBM budget.
    """
    base_slots = int(min_slots)
    reserved = int(extra_reserved_bytes)
    pool_reserve = int(prefix_pool_reserve_bytes)
    if base_slots < 1:
        raise ValueError(f"min_slots must be positive, got {min_slots!r}")
    if reserved < 0:
        raise ValueError(f"extra_reserved_bytes must be non-negative, got {extra_reserved_bytes!r}")
    if pool_reserve < 0:
        raise ValueError(
            f"prefix_pool_reserve_bytes must be non-negative, got {prefix_pool_reserve_bytes!r}"
        )
    available = int(budget.budget_gib * _GIB)
    baseline = (
        k31_dp8_prefill_bytes(
            decode_slots, workspace, budget, dp8_kda_slots=base_slots
        )
        + reserved
    )
    if baseline > available:
        raise ValueError(
            f"DP8 prefill baseline ({base_slots} slots) requires {baseline} bytes, "
            f"budget is {available}"
        )
    headroom = available - baseline - pool_reserve
    extra = max(0, headroom // k31_dp8_kda_slot_bytes())
    return base_slots + extra


def dp8_moe_overlap_ring_bytes(chunk_rows: int) -> int:
    """Exact device bytes of the persistent MoE combined overlap ring in DP8.

    With 2-slot double-buffered (FP32 + BF16) combined buffers at ``chunk_rows``
    node rows (latent width 3584): ``2 * chunk_rows * 3584 * (4 + 2)``, which
    equals ``3 * chunk_rows * 3584 * 4``.
    """
    return 3 * int(chunk_rows) * 3584 * 4


def kimi_prefix_pool_workspace_bytes(
    *, machine_family: MachineFamily | None, attention_group_size: int,
    is_k3: bool, world_size: int, prefill_attention_group_size: int | None = None,
    grouped_chunk_rows: int | None = None,
) -> int:
    """Return the forward's reserve under the in-wave prefill prefix pool.

    0 leaves the pool off. Decode TP8 supports both TP8 and DP8 prefill. K3 takes
    its profile row's reserve; the 48B takes its per-family reserve. K3
    prefix reuse has no cross-wave materialization path, so it runs on the
    pool or not at all.
    """
    group_size = int(attention_group_size)
    if group_size <= 0:
        raise ValueError("attention_group_size must be positive")
    if group_size != K3_PROFILE_ATTENTION_GROUP_SIZE:
        return 0
    family = _require_family(machine_family)
    if is_k3:
        profile = k3_engine_profile(family, world_size)
        if prefill_attention_group_size == 1:
            if world_size != 8 or family != MachineFamily.B300:
                raise ValueError("DP8 prefill with TP8 decode requires eight B300 GPUs")
            # Worker reads free HBM AFTER allocating phase weights and states.
            # Reserve local-row scratch plus the larger of the extra 96-vs-12
            # head DP8 DSA or KDA segment buffers, plus the 3-slot FP32 MoE
            # overlap ring sized to ``prefill_grouped_chunk_rows``.
            from batchgen.ops.attention.mla.sparse_dispatch import _TRTLLM_PREFILL_ROW_CHUNK
            from batchgen.ops.attention.mla.trtllm_gen_mla import head_chunks
            from batchgen.models.moonshotai.kimi_linear.serving_modules import (
                KDA_PREFILL_SEGMENT_TOKENS,
            )

            rows = profile.prefill_micro_batch_token_cap // world_size
            extra_heads = 96 - 12
            latent = rows * extra_heads * (512 * 2 + 64)
            # At the final cat, the joined query, its last contiguous
            # head slice and both split and joined outputs coexist. TP8
            # needs only its joined query and one output per launch.
            start, end = head_chunks(96)[-1]
            launch = min(rows, _TRTLLM_PREFILL_ROW_CHUNK)
            split = launch * ((extra_heads + end - start) * 576 + (192 - 12) * 512)
            dsa_extra = (latent + split) * 2
            # Full-width DP8 KDA prefill segment (96 vs 12 heads, head_dim=128):
            # qkv (3) + conv q/k/v (3) + g_fp32 (2) + z (1) + o (1) +
            # FLA chunk_kda intermediates (w, u, chunk_h, v_new, A, scratch = 8)
            # = 18 BF16 tensor-equivalents per extra head.
            kda_seg_rows = min(rows, KDA_PREFILL_SEGMENT_TOKENS)
            kda_extra = kda_seg_rows * extra_heads * 128 * 18 * 2
            # Persistent MoE combined overlap ring in StreamedSP8MXFP4MoELayer._overlap_fused.
            chunk_rows = (
                profile.prefill_grouped_chunk_rows
                if grouped_chunk_rows is None else int(grouped_chunk_rows)
            )
            moe_overlap_ring = dp8_moe_overlap_ring_bytes(chunk_rows)
            return (
                streamed_prefill_workspace_bytes(rows)
                + max(dsa_extra, kda_extra)
                + moe_overlap_ring
            )
        return profile.prefix_pool_workspace_bytes
    return KL48_PREFIX_POOL_WORKSPACE_BYTES[family]


def _require_family(machine_family: MachineFamily | None) -> MachineFamily:
    if machine_family is None:
        raise ValueError(
            "an attention-TP8 Kimi plan is machine-dependent and needs the "
            "machine family (pass device_facts to KimiLinearPlanner)"
        )
    return MachineFamily(machine_family)


class KimiLinearPlanner(BasePlanner):
    """Planner specialized for Kimi-Linear (48B-A3B, KDA + NoPE-MLA hybrid).

    - 27 layers: 20 KDA (linear attention, no KV) + 7 NoPE-MLA (paged KV,
      kv_lora_rank 512 + qk_rope_head_dim 64 per token, BF16).
    - 256 BF16 routed experts (moe_intermediate 1024) + 1 shared, top-8.
    - KV is only stored for MLA layers; KDA state lives in a separate
      Python-side pool (KDAStateGPUManager), not in KV_Storage.
    """

    # 256 experts * 3 projections * 1024 moe_intermediate / 8 top-k —
    # lighter per-token compute than K2.5; keep H20 MoE magic num.
    MAGIC_NUM = 672_000
    DEFAULT_MEM_FRAC = 0.85
    NUM_EXPERTS = 256

    def __init__(self, is_k3: bool = False, stream_all_modules: bool = None,
                 attention_group_size: int = 1,
                 device_facts: DeviceFacts | None = None,
                 enable_deepep: bool = False,
                 k3_moe_decode_impl: str | None = None,
                 decode_graph_capturable: bool = True,
                 num_kda_slots: int | None = None,
                 planned_row_context: int | None = None,
                 gpu_memory_frac: float | None = None,
                 prefill_attention_group_size: int | None = None,
                 replicated_query_bytes: int = dcp_query_weight_bytes()):
        """``is_k3`` selects the K3 (2.8T, 93L/896E) branch of the plan.

        Passed by ``KimiLinearInitializer`` from its own ``is_k3`` (which is
        derived from the checkpoint's ``config.json``, not from the model
        name). Default False keeps the validated 48B plan byte-identical.

        ``stream_all_modules`` defaults on only for single-shard K3 attention.
        Head-parallel attention keeps dense modules resident. Passing True with
        ``is_k3=False`` is the PREFILL_PLAN M3 rehearsal — force the 48B to
        stream all four rings and check its logits are unchanged, on a model
        whose right answer is already known.

        ``attention_group_size`` (G, default 1) is the head-parallel TP degree
        for KDA (M2a). G=1 is the validated single-shard path, byte-identical
        to before. G>1 slices the ``kda_num_heads`` projections across G ranks
        (attn_tp sub-group), each rank owning ``kda_num_heads // G`` heads and
        summing the o_proj partials with an all_reduce; the PSM derives the
        sub-group layout from this value.

        ``device_facts`` identifies the machine (``detect_device_facts``).
        Attention-TP8 plans are machine-dependent: they classify it into a
        machine family and read that family's profile row, and refuse to plan
        without facts. Other group sizes plan machine-independent values.
        """
        super().__init__()
        self.is_k3 = is_k3
        self.attention_group_size = int(attention_group_size)
        self.prefill_attention_group_size = prefill_attention_group_size
        self.num_kda_slots = num_kda_slots
        self.planned_row_context = planned_row_context
        self.gpu_memory_frac = gpu_memory_frac
        self.replicated_query_bytes = replicated_query_bytes
        for flag, value in (("--num-kda-slots", num_kda_slots),
                            ("--planned-row-context", planned_row_context)):
            if value is not None and (
                not is_k3 or self.attention_group_size != K3_PROFILE_ATTENTION_GROUP_SIZE
                or not isinstance(value, int) or isinstance(value, bool) or value < 1
            ):
                raise ValueError(f"{flag} requires Kimi-K3 attention TP8 and a positive integer")
        # Kimi-K3 decode MoE exchange (server --enable-deepep): False=NCCL, True=DeepEP
        self.enable_deepep = bool(enable_deepep)
        # Kimi-K3 decode-MoE implementation (--k3-moe-decode-impl): a
        # named selection between versioned alternatives; non-default
        # values are only meaningful on the K3 branch.
        from .k3.mxfp4_layout import device_facts_are_blackwell, resolve_moe_decode_impl
        from batchgen.ops.moe.fused_moe_mxfp4_flashinfer import (
            assert_fused_decode_supported,
            is_shuffled_native_fp4_impl,
            normalize_moe_decode_impl,
        )

        self.k3_moe_decode_impl = normalize_moe_decode_impl(
            resolve_moe_decode_impl(k3_moe_decode_impl, device_facts)
        )
        if is_k3 and device_facts_are_blackwell(device_facts) and self.k3_moe_decode_impl == "marlin":
            raise ValueError("Blackwell requires native MXFP4")
        if is_shuffled_native_fp4_impl(self.k3_moe_decode_impl):
            if not is_k3:
                raise ValueError(
                    "--k3-moe-decode-impl selects the Kimi-K3 decode MoE "
                    f"implementation; got {self.k3_moe_decode_impl!r} on a non-K3 plan"
                )
            assert_fused_decode_supported(
                decode_impl=self.k3_moe_decode_impl, deepep=self.enable_deepep,
            )
        # Kimi-K3 decode-MoE parallel layout (--decode-moe-tp). TP
        # slices every expert's intermediate dim across the world; the marlin
        # S1 kernel requires prob_n % 256 == 0, which the TP slice violates
        # (3072/8 = 384), so TP requires a shuffled native FP4 implementation.
        # Whether every MLA decode kernel the model runs on this device can be
        # captured: paged_decode.graph_capturable, and for K3.1 also
        # sparse_dispatch.graph_capturable (the initializer passes the live
        # value, Hopper-era callers keep True).
        self.decode_graph_capturable = bool(decode_graph_capturable)
        self.device_facts = device_facts
        self.machine_family = (
            None if device_facts is None else classify_machine_family(device_facts)
        )
        # M2b: G>1 runs head-parallel KDA, whose RESIDENT load path (M2a)
        # requires stream_all_modules OFF -- the streamed-KDA head-shard seam
        # is unwired (PSM raises NotImplementedError). K3 streams only at G=1
        # (where 90 GiB/rank attn+kda+shared cannot fit resident); G>1 shards
        # the KDA (~7 GiB/rank) and goes fully resident. Explicit arg wins.
        if stream_all_modules is None:
            self.stream_all_modules = is_k3 and self.attention_group_size == 1
            if is_k3 and self.attention_group_size > 1:
                import logging
                logging.getLogger(__name__).warning(
                    "[K3] attention_group_size=%d>1 -> stream_all_modules=False "
                    "(resident head-parallel KDA)", self.attention_group_size)
        else:
            self.stream_all_modules = bool(stream_all_modules)
        if is_k3:
            # `_compute_batch_configs` runs before `_adjust_config_for_model`
            # and asserts NUM_EXPERTS // world_size > 0; K3 has 896, not 256.
            # Every value it derives from this is overwritten below (F6).
            self.NUM_EXPERTS = 896

    def __version__(self):
        return "0.1.0"

    def _k3_profile(self) -> K3EngineProfile | None:
        """The K3 profile row of this plan, or None for a layout without one.

        K3 at attention TP8 is the machine-dependent layout; it needs the
        machine family and a row for (family, world size), and refuses by
        name otherwise. The 48B and non-TP8 K3 plans are machine-independent.
        """
        if not (
            self.is_k3
            and self.attention_group_size == K3_PROFILE_ATTENTION_GROUP_SIZE
        ):
            return None
        return k3_engine_profile(
            _require_family(self.machine_family), self.world_size
        )

    def _sequence_slots(self, profile: K3EngineProfile) -> int:
        """Plan against this launch's decode KV layout and binding rank."""
        if profile.kda_slots_basis == "kv-solve":
            capacity = self._kv_solved_slots(profile)
        else:
            if self.planned_row_context is not None:
                raise ValueError("--planned-row-context needs a KV-solved machine profile")
            capacity = profile.kda_user_slots
            attention = self.config.Basic_Config.server_layout.decode.attention
            if dcp_replicate_q_proj(self.model_type, attention):
                capacity = min(capacity, self._kv_solved_slots(profile))
        if self.num_kda_slots is not None:
            if self.num_kda_slots > capacity:
                raise ValueError(f"--num-kda-slots {self.num_kda_slots} exceeds capacity {capacity}")
            return self.num_kda_slots
        slots = capacity // self.attention_group_size * self.attention_group_size
        if slots < 1:
            raise ValueError(f"decode capacity {capacity} cannot fund one attention group")
        return slots

    def _launch_budget(self, profile: K3EngineProfile):
        basic = self.config.Basic_Config
        attention = basic.server_layout.decode.attention
        return profile.decode_budget.for_launch(
            total_bytes=self.device_facts.total_memory_bytes,
            memory_fraction=self.gpu_memory_frac,
            transport=basic.decode_comm_backend,
            resident_query_bytes=(self.replicated_query_bytes
                                  if dcp_replicate_q_proj(self.model_type, attention) else 0),
        )

    def _kv_solved_slots(self, profile: K3EngineProfile) -> int:
        from batchgen.ops.attention.mla.context_parallel import KVOwnership, binding_page_demand
        from batchgen.contracts.parallel_declaration import KV_CONTEXT_PARALLEL

        basic = self.config.Basic_Config
        attention = basic.server_layout.decode.attention
        primary = self.config.Host_Paged_KV_Config
        page_size = primary.page_size
        ownership = (KVOwnership(attention.group_size, page_size)
                     if attention.kv_shard == KV_CONTEXT_PARALLEL else None)
        budget = self._launch_budget(profile)
        context = self.planned_row_context or budget.full_length_tokens
        pages = (context + page_size - 1) // page_size
        local_pages = binding_page_demand(pages, page_size, ownership)
        bytes_per_layer = primary.bytes_per_token
        if self.model_type == "kimi_k31":
            from .dsa_runtime import SERVED_INDEX_HEAD_DIM
            from .k3.tensor_map import K31_INDEX_K_SCALE_BYTES

            bytes_per_layer += SERVED_INDEX_HEAD_DIM + K31_INDEX_K_SCALE_BYTES

        return floor(solve_kda_user_slots(
            budget,
            extra_physical_slots=1 + self.config.GPU_Buffer_Config.kda_prefix_segment_slots,
            kv_bytes_per_token=primary.num_layers * bytes_per_layer,
            local_context_tokens=local_pages * page_size,
        ))

    def _set_default_configs(self):
        super()._set_default_configs()
        basic = self.config.Basic_Config
        basic.kv_dtype = resolve_primary_kv_dtype(basic.kv_dtype)
        basic.kv_dtype_torch = getattr(torch, basic.kv_dtype)
        # Size the actual target's KV pages even when planning off device.
        self.config.Host_Paged_KV_Config = primary_kv_layout(
            basic.kv_dtype, is_k3=self.is_k3,
            sm_major=self.device_facts.compute_capability[0] if self.device_facts else None,
        )

    def _adjust_config_for_model(self):
        """Kimi-Linear specific config adjustments."""
        # Machine-dependent knobs come from the K3 profile row of this
        # (machine family, world size) at attention TP8; every other layout
        # plans machine-independent values.
        k3_profile = self._k3_profile()
        batching = self.config.Module_Batching_Config
        # The decode-MoE IMPLEMENTATION choice travels in the config; the
        # decode-MoE SCHEME does not - it is read back from the resolved
        # PhaseLayout (decode_moe_mode_of_layout), so there is only one
        # carrier of it (K5).
        batching.k3_moe_decode_impl = self.k3_moe_decode_impl
        batching.mixed_comm_persistent_across_prefill = False
        self.config.GPU_Buffer_Config.dp8_prefill_kda_slots = None

        # In-wave prefill prefix pool reserve; 0 leaves the pool off.
        batching.prefill_prefix_pool_workspace_bytes = (
            kimi_prefix_pool_workspace_bytes(
                machine_family=self.machine_family,
                attention_group_size=self.attention_group_size,
                is_k3=self.is_k3,
                world_size=self.world_size,
            )
        )
        pool_segment_slots = (
            _K3_PREFIX_SEGMENT_STATE_SLOTS
            if batching.prefill_prefix_pool_workspace_bytes > 0
            else 0
        )
        self.config.GPU_Buffer_Config.kda_prefix_segment_slots = pool_segment_slots

        # Kimi-Linear context: model_max_length=1048576. The admission
        # scheduler enforces the persistent KDA sequence limit; this token cap
        # is a separate bound on temporary prefill scratch and must not be
        # mistaken for a KDA-slot limit.
        if k3_profile is not None:
            batching.prefill_micro_batch_token_cap = (
                k3_profile.prefill_micro_batch_token_cap
            )
            batching.resident_ep_prefill_token_cap = (
                k3_profile.resident_ep_prefill_token_cap
            )
            batching.k3_resident_prefill_chunk_rows = (
                k3_profile.resident_prefill_chunk_rows
            )
            batching.k3_prefill_collective_stripe_threshold_rows = (
                k3_profile.prefill_collective_stripe_threshold_rows
            )
            batching.k3_prefill_grouped_chunk_rows = (
                k3_profile.prefill_grouped_chunk_rows
            )
        else:
            batching.prefill_micro_batch_token_cap = (
                _K3_NON_TP8_HEAD_PARALLEL_PREFILL_TOKEN_CAP
                if self.is_k3 and self.attention_group_size > 1
                else _KIMI_DEFAULT_PREFILL_TOKEN_CAP
            )
            batching.resident_ep_prefill_token_cap = 0
            batching.k3_resident_prefill_chunk_rows = 0
            batching.k3_prefill_collective_stripe_threshold_rows = (
                _KIMI_DEFAULT_PREFILL_COLLECTIVE_STRIPE_THRESHOLD_ROWS
            )
            batching.k3_prefill_grouped_chunk_rows = (
                _KIMI_DEFAULT_PREFILL_GROUPED_CHUNK_ROWS
            )

        # F6: _compute_batch_configs() ran before this method with generic
        # expert-residency math; this model needs its own buffer sizing.
        # Override all three results here — this method runs last, so the
        # values stick:
        # (a) Decode expert staging buffers: 8 slots (the decode ring; the
        #     prefill ring is planned separately, two layers deep).
        #     The memory-based split left 7-9 buffers. Kept non-zero under
        #     resident-EP decode (which streams nothing — the worker only
        #     starts the decode H2D streamer when the PSM returns a non-empty
        #     routed_expert task): 8 slots ~ 113 MB keep the
        #     decode_moe_mode="streamed" fallback launchable without
        #     re-planning.
        self.config.GPU_Buffer_Config.num_decoding_module_buffer["routed_expert"] = 8
        # (b) Zero persistent experts FOR THE ENGINE: this field is consumed
        #     Python-side only (base_planner sizing, other models' PSMs; the
        #     C++ engine reads model_config.num_local_experts in
        #     core/utils.cpp:357, never EP_Config) — it does NOT size the
        #     resident-EP decode shards, which the Kimi PSM keeps fully
        #     Python-side. 0 states the engine-facing contract: all streamed
        #     (prefill streams all 256 experts/rank, persistent=False).
        self.config.EP_Config.num_local_expert_per_layer = 0
        # (c) Decode admission cap — consumed by the worker as the per-rank
        #     max decode sequences (batchgen_worker rank_counts checks); the
        #     base leaves it None -> TypeError on first decode admission.
        #     16/rank x 8 ranks = single-wave admission of a 128-seq batch.
        #     Also bounds the resident-EP decode collective layout
        #     (num_tokens_per_rank <= 16 -> <= 128-row global buffer).
        self.config.Module_Batching_Config.MoE_decoding_micro_batch_size = 16

        # M4 P0.3 — decode MoE execution mode, read by the PSM at
        # configure_decoding (config-driven, no env vars):
        #   "resident_ep": stacked EP-8 BF16 shards resident on GPU
        #                  (~11.8 GB/rank) + fused_moe_bf16 + all_reduce;
        #   "streamed":    legacy per-expert host streaming (fallback;
        #                  ~94 GB H2D/step -> ~0.5 tok/s floor).
        self.config.EP_Config.decode_moe_mode = "resident_ep"

        # KDA conv/recurrent state-pool slots (peak concurrent sequences the
        # PSM pools can hold). Config-driven — replaces the retired
        # BATCHGEN_KDA_STATE_SLOTS env var (M1-C). One slot is reserved by the
        # Phase-A decode graph as the padding/warmup scratch slot.
        self.config.GPU_Buffer_Config.kda_state_slots = 256 + pool_segment_slots

        # M5.2 Phase-A CUDA-graph decode (per-layer attention spans; MoE stays
        # eager because its resident-EP forward runs NCCL collectives). Read by
        # the PSM at configure_decoding — config-driven, no env vars.
        #   "eager":   no graphs (default until the M5.5 gates pass);
        #   "graph":   replay the captured spans;
        #   "compare": replay AND run the eager span, logging max|delta|.
        # A batch can override per request with
        # debug_state.kimi_decode_graph_mode.
        self.config.Basic_Config.decode_graph_mode = "eager"
        # Per-rank decode buckets; the top bucket must cover
        # MoE_decoding_micro_batch_size (16 rows/rank above).
        self.config.Basic_Config.decode_graph_buckets = [1, 2, 4, 8, 16]
        # Steps between graph-vs-eager comparisons in "compare" mode.
        self.config.Basic_Config.decode_graph_compare_every = 64

        # M-PR-6 — stream attn / kda_attn / shared_expert as well as the
        # routed experts. Read by the PSM at configure_prefill. OFF for the
        # 48B so its validated path keeps every weight resident, bit-for-bit.
        self.config.Basic_Config.stream_all_modules = self.stream_all_modules

        if self.is_k3:
            batching.k3_shard_latent_projections = bool(k3_profile and k3_profile.shard_latent_projections)
            batching.k3_shard_vocab_parallel = bool(k3_profile and k3_profile.shard_vocab_parallel)
        self.config.Basic_Config.server_layout = kimi_linear_server_layout(
            self.config, self.world_size, is_k3=self.is_k3,
            attention_group_size=self.attention_group_size,
        )
        dp8_workspace = self._dp8_prefill_workspace(k3_profile)
        if self.is_k3:
            self._adjust_config_for_k3(k3_profile, dp8_workspace)
        # The prefill weight rings are planned by the base planner after this
        # method returns (_plan_prefill_rings over
        # _prefill_streamed_modules_per_layer), for EVERY layout: the rings
        # used to be sized only under stream_all_modules, which left K3's
        # resident-TP8 ``ep8:streamed`` prefill on the base default of 8
        # routed slots and drained the expert ingress every eight experts.

    def _dp8_prefill_workspace(self, profile) -> int | None:
        """Return the candidate DP8 workspace only for a supported layout."""
        requested = self.prefill_attention_group_size
        if requested == self.attention_group_size:
            return None
        if (profile is None or self.model_type != "kimi_k31"
                or self.machine_family != MachineFamily.B300 or self.world_size != 8
                or self.device_facts.total_memory_bytes < 250 * _GIB
                or self.stream_all_modules or self._prefill_moe_layout() != ("streamed_sp8", 8)):
            if requested is not None:
                raise ValueError("DP8 prefill requires Kimi-K3.1 TP8 decode and streamed EP8 on B300")
            return None
        if requested not in (None, 1):
            raise ValueError(f"unsupported prefill attention TP {requested} with TP8 decode")
        return kimi_prefix_pool_workspace_bytes(
            machine_family=self.machine_family, attention_group_size=8,
            prefill_attention_group_size=1, is_k3=True, world_size=8,
        )

    def _resolve_dp8_prefill(self, profile, workspace: int, users: int) -> int:
        """Intersect the decode page/state limit with DP8's pinned state limit."""
        basic = self.config.Basic_Config
        budget = self._launch_budget(profile)
        available = int(budget.budget_gib * _GIB)
        reserved = 1 + self.config.GPU_Buffer_Config.kda_prefix_segment_slots
        dcp = dcp_replicate_q_proj(self.model_type, basic.server_layout.decode.attention)
        if dcp and self.num_kda_slots is None:
            # Decode state stays resident during prefill. Only the indexed
            # user rows vary; the null row, scratch, segments and DP8 pools
            # are already included in this fixed charge.
            fixed = k31_dp8_prefill_bytes(reserved, workspace, budget)
            capacity = (available - fixed) // K3_GEOMETRY.kda_indexed_slot_bytes
            group = self.attention_group_size
            if capacity < group:
                raise ValueError("DP8 prefill cannot fund one decode attention group")
            users = min(users, capacity // group * group)
        required = k31_dp8_prefill_bytes(users + reserved, workspace, budget)
        if required > available:
            if self.prefill_attention_group_size == 1 or dcp:
                raise ValueError(f"DP8 prefill requires {required} bytes, budget is {available}")
            return users
        basic.server_layout = kimi_linear_server_layout(
            self.config, self.world_size, is_k3=True,
            attention_group_size=8, prefill_attention_group_size=1,
        )
        batching = self.config.Module_Batching_Config
        batching.prefill_micro_batch_token_cap = profile.prefill_micro_batch_token_cap // 8
        # Double the DP8 MoE stripe width from 65,536 -> 131,072 node rows
        # (16,384 local rows x 8 ranks, 4 stripes/layer) whenever the exact HBM
        # budget fits the wider overlap ring without cutting decode slots.
        wide_chunk_rows = 2 * profile.prefill_grouped_chunk_rows
        extra_ring = (
            dp8_moe_overlap_ring_bytes(wide_chunk_rows)
            - dp8_moe_overlap_ring_bytes(profile.prefill_grouped_chunk_rows)
        )
        if k31_dp8_prefill_bytes(users + reserved, workspace + extra_ring, budget) <= available:
            batching.k3_prefill_grouped_chunk_rows = wide_chunk_rows
            batching.prefill_prefix_pool_workspace_bytes = workspace + extra_ring
        else:
            batching.k3_prefill_grouped_chunk_rows = profile.prefill_grouped_chunk_rows
            batching.prefill_prefix_pool_workspace_bytes = workspace
        # Keep mixed_comm VMM workspaces mapped across prefill whenever the
        # exact K3 prefill budget has headroom for the transport + optional
        # CAKE/fusion workspaces, avoiding 5x VMM/IPC teardown+restore per switch.
        final_workspace = batching.prefill_prefix_pool_workspace_bytes
        transport_bytes = round(budget.transport_gib * _GIB)
        batching.mixed_comm_persistent_across_prefill = bool(
            basic.decode_comm_backend == "mixed_comm"
            and k31_dp8_prefill_bytes(users + reserved, final_workspace, budget)
            + transport_bytes
            <= available
        )
        # Fund as many DP8 prefill KDA slots as the remaining K3 prefill budget
        # allows, strictly after decode slots, wide MoE stripes, persistent
        # transport, and the in-wave prefix pool reserve are settled (C1, C5, C7, K3).
        extra_reserved = (
            transport_bytes if batching.mixed_comm_persistent_across_prefill else 0
        )
        prefix_pool_reserve = (
            k31_dp8_prefix_pool_reserve_bytes(batching.prefill_micro_batch_token_cap)
            if final_workspace > 0
            else 0
        )
        self.config.GPU_Buffer_Config.dp8_prefill_kda_slots = solve_k31_dp8_kda_slots(
            users + reserved,
            final_workspace,
            budget,
            extra_reserved_bytes=extra_reserved,
            prefix_pool_reserve_bytes=prefix_pool_reserve,
            min_slots=K31_DP8_KDA_SLOTS,
        )
        return users

    def _prefill_moe_layout(self):
        """(prefill MoE path, expert group size) of the planned layout."""
        moe = self.config.Basic_Config.server_layout.prefill.moe
        return prefill_moe_path(moe), int(moe.group_size or 1)

    def _prefill_streamed_modules_per_layer(self) -> dict:
        """Instances of each module type this GPU streams per prefill layer.

        Attention (one MLA ``attn`` or one KDA ``kda_attn`` per layer) and the
        shared expert stream only under ``stream_all_modules``; otherwise they
        are resident and their rings get zero slots (the PSM's copy task never
        lists them). Every type keeps its key: GPU_Weight_Buffer::Init
        iterates this map, and a streamed type without a key would have no
        slot at all.

        Routed experts follow the planned prefill MoE slot:
          * ``streamed`` (dp): every rank streams all experts of a layer;
          * ``streamed_sp8`` (ep over the group): this rank's partition,
            e.g. 896 / 8 = 112 experts per GPU per layer on K3 TP8;
          * ``streamed_tp``: this rank's 1/group slice of every expert, one
            slot per expert;
          * ``resident_ep``: nothing streams.
        """
        dense = 1 if self.stream_all_modules else 0
        path, group = self._prefill_moe_layout()
        if path in ("streamed", "streamed_tp"):
            routed = self.NUM_EXPERTS
        elif path == "streamed_sp8":
            if self.NUM_EXPERTS % group:
                raise ValueError(
                    f"{self.NUM_EXPERTS} routed experts do not split over the "
                    f"{group}-rank streamed expert group"
                )
            routed = self.NUM_EXPERTS // group
        elif path == "resident_ep":
            routed = 0
        else:  # prefill_moe_path raises for an unknown slot; keep it loud
            raise ValueError(f"no prefill ring plan for MoE path {path!r}")
        return {
            "attn": dense,
            "kda_attn": dense,
            "shared_expert": dense,
            "routed_expert": routed,
        }

    def _prefill_ring_hbm_accounting(self, streamed_per_layer):
        """Upper bound on ring bytes after mandatory prefill reservations.

        The measured prefill_non_expert_gib includes an old ring and is
        rounded. Subtracting it again could falsely prove a deficit. Count
        only disjoint, byte-sized reservations. Other allocations can reduce
        the actual free memory, so fitting this bound is no guarantee of fit.
        """
        profile = self._k3_profile()
        if profile is None or self.stream_all_modules:
            return None
        path, group = self._prefill_moe_layout()
        if not streamed_per_layer["routed_expert"]:
            return None

        slot = K3_GEOMETRY.routed_expert_bytes
        if path == "streamed_tp":
            if slot % group:
                raise ValueError(f"{slot} B expert cannot split over {group} ranks")
            slot //= group
        # SP8 holds local and compute shards in addition to the engine ring.
        shards = 0
        if path in ("streamed_sp8", "streamed_tp"):
            shards = 2 * streamed_per_layer["routed_expert"] * slot
        fraction = self.gpu_memory_frac
        if fraction is None:
            fraction = profile.decode_budget.gpu_memory_frac
        if not 0 < fraction <= 1:
            raise ValueError("GPU memory fraction must be in (0, 1]")
        budget = int(self.device_facts.total_memory_bytes * fraction)
        workspace = self.config.Module_Batching_Config.prefill_prefix_pool_workspace_bytes
        return {"routed_expert": slot}, budget - workspace - shards

    def _adjust_config_for_k3(self, profile: K3EngineProfile | None, dp8_workspace: int | None):
        """K3 (93 layers, 896 experts, MXFP4) overrides. Runs last.

        The 48B keeps attn/kda_attn/shared_expert resident. K3 cannot: at
        measured per-module sizes (k3_module_shapes, cross-checked against the
        released index) residency alone is

            69 KDA  x 846.67 MiB = 57.05 GiB
            24 MLA  x 442.88 MiB = 10.38 GiB
            92 shrd x 252.00 MiB = 22.64 GiB
                                 = 90.07 GiB

        against 95.58 GiB of HBM, before the skeleton, the KDA state pools, the
        expert ring, activations or the CUDA context. Streaming all four module
        types is what makes 8xH20 possible at all.
        """
        # KDA conv/recurrent state pools. At K3 dimensions, an unsharded slot
        # is 428.6 MiB; TP8 KDA makes it 53.57 MiB/rank. The profile row sets
        # the user-visible sequence capacity (the non-TP8 plan keeps four),
        # then one separate physical item is allocated for CUDA-graph
        # padding/warmup. The graph reserves that item before readiness, so
        # admission still sees exactly the user capacity instead of silently
        # losing one sequence.
        sequence_slots = (self._sequence_slots(profile) if profile is not None
                          else _K3_NON_TP8_KDA_USER_SLOTS)
        if dp8_workspace is not None:
            sequence_slots = self._resolve_dp8_prefill(profile, dp8_workspace, sequence_slots)
        self.config.Module_Batching_Config.k3_deepep_ll = k3_deepep_low_latency(
            sharded_latent=self.config.Module_Batching_Config.k3_shard_latent_projections,
            enable_deepep=self.enable_deepep,
        )
        self.config.GPU_Buffer_Config.kda_state_slots = (
            sequence_slots + 1
            + self.config.GPU_Buffer_Config.kda_prefix_segment_slots
        )

        # This is a per-node sequence cap under TP8: every rank in the node
        # holds the same sequence set. Keep the graph top bucket equal to that
        # cap.
        self.config.Module_Batching_Config.MoE_decoding_micro_batch_size = (
            sequence_slots
        )
        # Always capture the admission cap, including caps between candidates.
        self.config.Basic_Config.decode_graph_buckets = sorted({
            bucket
            for bucket in _DECODE_GRAPH_BUCKET_CANDIDATES
            if bucket <= sequence_slots
        } | {int(sequence_slots)})
        # Whole-model capture (collectives included) -- the analogue of
        # SGLang's --cuda-graph-backend-decode full. Eager K3 decode on H200
        # is latency-bound: ~0.3 s/step at 192 rows AND at 72 rows (93 layers
        # of launches + per-layer NCCL), so the long-generation tail of a
        # 512x4096 run cost r20 ~20 min at 72/192 occupancy. Falls back to
        # eager per step when any EP rank is empty. Batch-level override:
        # debug_state.kimi_decode_graph_mode. Every TP8 profile row takes
        # it; the non-TP8 four-slot plan keeps its validated eager path.
        # The captured path also needs a graph-capturable dense MLA decode
        # kernel (paged_decode.graph_capturable: Hopper today).
        if profile is not None and self.decode_graph_capturable:
            self.config.Basic_Config.decode_graph_mode = "graph"

    def get_module_shapes(self) -> dict:
        """Return Kimi-Linear specific tensor shapes."""
        return {
            "hidden_size": 2304,
            "num_attention_heads": 32,
            "num_kv_heads": 1,  # MLA — all heads compress KV
            "num_layers": 27,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "expert_hidden_size": 1024,  # moe_intermediate_size
            "kv_lora_rank": 512,
            "q_lora_rank": None,  # direct q_proj (no q lora)
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
        }
