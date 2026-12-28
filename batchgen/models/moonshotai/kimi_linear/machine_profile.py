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

"""Per-machine Kimi engine profiles (K3 TP8 rows, Kimi-Linear-48B reserve).

Every machine-dependent K3 knob lives in one row keyed by machine family
(``batchgen.hardware.machine_family``) and topology (node count; attention
TP group size 8). Each value carries its source in ``sources``: a dated
measurement, a stated derivation, or "provisional". The planner reads the
row and nothing else; a (family, topology) pair without a row is refused by
name instead of borrowing another machine's constants.

The physical inputs behind the rows (``K3_GEOMETRY``, ``K3_FAMILY_RATES``
and each row's ``decode_budget``) are recorded next to the rows so the unit
tests recompute the derivations: the streamed prefill cap against the
weight-stream crossover and the HBM budget, the resident prefill cap against
the HBM beside the resident shard, and the KDA slot count against the GPU
KV solve.

Every row prefills in a streamed mode by default: all TP8 rows shard the
LatentMoE projections, so the parallel strategy manager's server prefill
mode is ``streamed_sp8``; resident-EP prefill stays a batch-level override.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from fractions import Fraction
from types import MappingProxyType
from typing import Mapping

from batchgen.hardware.machine_family import MachineFamily, signature_for

_GIB = 1024 ** 3
_MIB = 1024 ** 2

#: The attention TP group size every K3 profile row is planned for.
K3_PROFILE_ATTENTION_GROUP_SIZE = 8


class UnsupportedK3TopologyError(ValueError):
    """No K3 profile row exists for this machine family and topology."""


@dataclass(frozen=True)
class K3Geometry:
    """K3 checkpoint geometry the derivations use (read from the layout)."""

    routed_expert_bytes: int = 17_547_264  # one MXFP4 expert incl. scales
    routed_experts: int = 896
    moe_layers: int = 92  # 93 layers, first one dense
    mla_layers: int = 24
    mla_latent_width: int = 576  # kv_lora_rank 512 + rope 64, BF16
    hidden_size: int = 7168
    # Historical budget measurements include one index per slot. Use the
    # indexed and null row costs below for the current allocator.
    kda_slot_bytes: int = 69 * (96 // 8) * 128 * (128 * 4 + 3 * (4 - 1) * 2) + 4

    @property
    def kda_null_slot_bytes(self) -> int:
        """Recurrent and convolution storage without a public slot index."""
        return self.kda_slot_bytes - 4

    @property
    def kda_indexed_slot_bytes(self) -> int:
        """Live state row with both zero-based and one-based int32 indices."""
        return self.kda_slot_bytes + 4

    @property
    def kv_bytes_per_token(self) -> int:
        """GPU MLA KV per token per rank (the latent is replicated under TP8)."""
        return self.mla_layers * self.mla_latent_width * 2

    def resident_shard_bytes(self, world_size: int) -> int:
        """Resident EP shard of the routed experts per rank."""
        return self.moe_layers * (self.routed_experts // world_size) * self.routed_expert_bytes

    def stream_bytes_per_layer(self, node_gpus: int = 8) -> int:
        """Routed-expert bytes one rank streams per MoE layer in streamed_sp8."""
        return (self.routed_experts // node_gpus) * self.routed_expert_bytes


K3_GEOMETRY = K3Geometry()


def dcp_query_weight_bytes(*, layers=K3_GEOMETRY.mla_layers, heads=96, q_head_dim=192,
                           q_lora_rank=1536, nope_dim=128, kv_lora_rank=512) -> int:
    """Extra resident BF16 weight bytes per rank, relative to head-sharded DSA."""
    if heads % K3_PROFILE_ATTENTION_GROUP_SIZE:
        raise ValueError("Replicated DSA queries require complete TP head groups")
    local_heads = heads // K3_PROFILE_ATTENTION_GROUP_SIZE
    # Prefill's local query projection aliases the decode slab. Its interleaved
    # K/V shard stays resident beside the separate contiguous all-head K matrix.
    extra_q = (heads - local_heads) * q_head_dim * q_lora_rank
    all_head_k = heads * nope_dim * kv_lora_rank
    return layers * (extra_q + all_head_k) * 2


#: Device memory one node row of a streamed K3 prefill pass needs on top of
#: what is in use when the pass starts, per rank. MEASURED 2026-11-19 on a
#: 4-node H200 group (Kimi-K3.1-Pro): a 262,144-row pass raised the reserved
#: memory from 46.1 GB at prefill configure to a 112.1 GB peak on the worst
#: rank; two prompt lengths at the same row count gave the same peak, so the
#: cost is per row, not per sequence. It supersedes the earlier lower bound
#: taken from an out-of-memory record.
K3_PREFILL_ACTIVATION_BYTES_PER_ROW = (112.1e9 - 46.1e9) / 262_144

#: Device memory left unplanned beside a cap-sized pass: allocator
#: fragmentation and the parts of a pass that do not grow with its rows.
K3_STREAMED_PREFILL_HEADROOM_GIB = 4.0


#: ``torch.ops._C_custom_ar.meta_size()`` of the serving vLLM build: the
#: synchronization Signal block at the head of the transport's meta buffer.
CUSTOM_AR_META_SIZE_BYTES = 4_864


def decode_custom_allreduce_device_gib() -> float:
    """Per-rank device GiB the default-ON decode TP-sum transport holds.

    Exact identity (custom_allreduce_adapter.custom_allreduce_device_bytes)
    over the measured meta size; the adapter recomputes the same figure from
    the live vLLM build at decode configure and logs it, so a serving vLLM
    whose meta size drifted from this constant is visible in the lifetime log.
    """
    from batchgen.distributed.device_communicators.custom_allreduce_adapter import (
        custom_allreduce_device_bytes,
    )

    return custom_allreduce_device_bytes(CUSTOM_AR_META_SIZE_BYTES) / _GIB


def decode_mixed_comm_device_gib() -> float:
    """Per-rank decode-time VMM GiB held by the 3-handler FlashInfer mixed_comm transport.

    Physical VMM backing is released on prefill entry and restored on decode entry.
    """
    from batchgen.distributed.device_communicators.mixed_comm_adapter import (
        MIXED_COMM_TP8_3HANDLER_VMM_BYTES,
    )

    return MIXED_COMM_TP8_3HANDLER_VMM_BYTES / _GIB


def streamed_prefill_workspace_bytes(token_cap: int) -> int:
    """Device memory a streamed pass of ``token_cap`` node rows must find free.

    The in-wave prefix pool takes what the device has free at prefill
    configure minus this workspace, so the workspace has to hold a whole
    cap-sized pass: a pool sized against a smaller figure leaves the first
    pool-served wave short and it runs out of memory.
    """
    return int(
        int(token_cap) * K3_PREFILL_ACTIVATION_BYTES_PER_ROW
        + K3_STREAMED_PREFILL_HEADROOM_GIB * _GIB
    )


@dataclass(frozen=True)
class K3FamilyRates:
    """Physical rates of one machine family for the prefill derivation.

    ``stream_seconds_per_layer``: time to stream one rank's 112 experts of one
    MoE layer. ``compute_seconds_per_row``: streamed-prefill compute per node
    row per layer per rank (a1). The crossover ``C* = B / a1`` is the wave
    size above which compute hides the weight stream.
    """

    stream_seconds_per_layer: float
    compute_seconds_per_row: float
    source: str


_A1_H200 = 77.6 / 93 / 524_288

K3_FAMILY_RATES: Mapping[MachineFamily, K3FamilyRates] = MappingProxyType({
    MachineFamily.H20: K3FamilyRates(
        stream_seconds_per_layer=0.090,
        compute_seconds_per_row=0.160 / 32_768,
        source=(
            "MEASURED: 84-90 ms layer supply floor on the distributed store "
            "(upper end used); ~160 ms per layer at 32,768 node rows "
            "(2026-11-01)"
        ),
    ),
    MachineFamily.H200: K3FamilyRates(
        stream_seconds_per_layer=K3_GEOMETRY.stream_bytes_per_layer() / 38e9,
        compute_seconds_per_row=_A1_H200,
        source=(
            "MEASURED: 38 GB/s effective host-to-device rate in serving "
            "(the slower of the measured rates); 77.6 s per 93-layer pass at "
            "524,288 node rows (2026-09-03)"
        ),
    ),
    MachineFamily.B300: K3FamilyRates(
        stream_seconds_per_layer=K3_GEOMETRY.stream_bytes_per_layer() / 50e9,
        compute_seconds_per_row=_A1_H200 / 2.2,
        source=(
            "ESTIMATED: host root ports run PCIe Gen5 x16 (link measured), "
            "rate 50 GB/s assumed; compute = H200 a1 / 2.2 (BF16 spec ratio)"
        ),
    ),
    MachineFamily.GB300: K3FamilyRates(
        stream_seconds_per_layer=K3_GEOMETRY.stream_bytes_per_layer() / 126e9,
        compute_seconds_per_row=_A1_H200 / 2.4,
        source=(
            "MEASURED rate: 126 GB/s cross-NUMA C2C (the slower of 212/126); "
            "ESTIMATED compute = H200 a1 / 2.4 (BF16 spec ratio)"
        ),
    ),
})


@dataclass(frozen=True)
class K3DecodeBudget:
    """Device-memory inputs of one row's decode-time HBM accounting.

    ``non_slot_base_gib`` is the device memory in use after decode
    configuration minus the KDA state pool (resident expert shard, decode
    parameters, CUDA context, collectives), before the GPU KV pool.
    ``prefill_non_expert_gib`` is the memory in use at the first iteration
    of a streamed prefill pass (resident shard released).
    """

    device_total_gib: float
    gpu_memory_frac: float
    non_slot_base_gib: float
    prefill_non_expert_gib: float
    graph_reserve_gib: float
    full_length_tokens: int
    source: str
    # Transport storage already included in the measured/derived non-slot base.
    transport_gib: float = 0.0

    def for_launch(self, *, total_bytes: int, memory_fraction: float | None,
                   transport: str | None, resident_query_bytes: int = 0) -> K3DecodeBudget:
        transport_gib = self.transport_gib
        if transport == "nccl":
            transport_gib = 0.0
        elif transport == "custom_ar":
            transport_gib = decode_custom_allreduce_device_gib()
        elif transport == "mixed_comm":
            transport_gib = decode_mixed_comm_device_gib()
        elif transport is not None:
            raise ValueError(f"Unknown decode collective backend {transport!r}")
        fraction = self.gpu_memory_frac if memory_fraction is None else memory_fraction
        if not 0 < fraction <= 1:
            raise ValueError("decode memory fraction must be in (0, 1]")
        extra_gib = resident_query_bytes / _GIB
        return replace(
            self, device_total_gib=total_bytes / _GIB, gpu_memory_frac=fraction,
            non_slot_base_gib=(self.non_slot_base_gib - self.transport_gib
                               + transport_gib + extra_gib),
            prefill_non_expert_gib=self.prefill_non_expert_gib + extra_gib,
            transport_gib=transport_gib,
        )

    @property
    def budget_gib(self) -> float:
        return self.device_total_gib * self.gpu_memory_frac


# Packed FP8 primary MLA KV (656 B/token/layer across 24 MLA layers).
K3_FP8_PACKED_KV_BYTES_PER_TOKEN = 24 * 656

# Per-GPU HBM delta of keeping routed_expert_down_proj [3584, 7168] and
# routed_expert_up_proj [7168, 3584] replicated instead of TP8-sharded across
# 92 MoE layers: 92 * 2 * (3584 - 448) * 7168 * 2 = 8,272,216,064 B.
K3_REPLICATED_LATENT_DELTA_BYTES = 92 * 2 * (3584 - 448) * 7168 * 2


def solve_kda_user_slots(
    budget: K3DecodeBudget,
    *,
    extra_physical_slots: int,
    geometry: K3Geometry = K3_GEOMETRY,
    kv_bytes_per_token: int | None = None,
    local_context_tokens: int | None = None,
) -> Fraction:
    """User slots funded beside resident weights, graph and non-user state.

    The local context includes the last allocated KV page on the binding rank.
    The profile reference is BF16 replicated KV at its full-length target.
    """
    context = budget.full_length_tokens if local_context_tokens is None else local_context_tokens
    kv_bpt = geometry.kv_bytes_per_token if kv_bytes_per_token is None else kv_bytes_per_token
    if context < 1 or kv_bpt < 1 or extra_physical_slots < 0:
        raise ValueError("KDA sizing needs positive KV geometry and nonnegative reserved slots")
    fixed_bytes = round((budget.non_slot_base_gib + budget.graph_reserve_gib) * _GIB)
    available = (
        int(budget.budget_gib * _GIB) - fixed_bytes
        - geometry.kda_null_slot_bytes
        - extra_physical_slots * geometry.kda_indexed_slot_bytes
    )
    return Fraction(available, geometry.kda_indexed_slot_bytes + context * kv_bpt)


def single_node_replicated_latent_fits(
    profile: "K3EngineProfile",
    *,
    kv_bytes_per_token: int,
    extra_physical_slots: int = 17,
) -> bool:
    """Whether single-node B300 sustains ``profile.kda_user_slots`` with
    replicated ``routed_expert_{down,up}_proj`` (eliminating the MoE dispatch
    all-gather and merging the routed latent + shared-expert reductions into
    one BF16 all-reduce).
    """
    if profile.family != MachineFamily.B300 or profile.num_nodes != 1:
        return False
    replicated_budget = replace(
        profile.decode_budget,
        non_slot_base_gib=(
            profile.decode_budget.non_slot_base_gib
            + K3_REPLICATED_LATENT_DELTA_BYTES / _GIB
        ),
    )
    solved = solve_kda_user_slots(
        replicated_budget,
        extra_physical_slots=extra_physical_slots,
        kv_bytes_per_token=int(kv_bytes_per_token),
    )
    return solved >= float(profile.kda_user_slots)


@dataclass(frozen=True)
class K3EngineProfile:
    """Every machine-dependent K3 knob for one (family, node count) at TP8."""

    family: MachineFamily
    num_nodes: int
    shard_latent_projections: bool
    shard_vocab_parallel: bool
    #: Measured per-node admission cap, or the replicated BF16 reference
    #: for a kv-solve profile. Such profiles solve again for each launch.
    kda_user_slots: int
    #: How ``kda_user_slots`` was chosen: "kv-solve" (``solve_kda_user_slots``
    #: on ``decode_budget``) or "measured: ..." / "inherited: ...".
    kda_slots_basis: str
    prefill_micro_batch_token_cap: int
    resident_ep_prefill_token_cap: int
    resident_prefill_chunk_rows: int
    prefill_grouped_chunk_rows: int
    prefill_collective_stripe_threshold_rows: int
    prefix_pool_workspace_bytes: int
    decode_budget: K3DecodeBudget
    #: Source of every knob above, keyed by field name.
    sources: Mapping[str, str]
    #: Knobs whose value knowingly violates its derivation, with the reason
    #: (a "stream-bound" cap, or a tracked overrun awaiting measurement).
    derivation_exceptions: Mapping[str, str] = field(default_factory=dict)

    @property
    def world_size(self) -> int:
        return self.num_nodes * signature_for(self.family).gpus_per_node


def k3_profile_knob_names() -> tuple[str, ...]:
    """The K3 knobs every row must source."""
    skip = {"family", "num_nodes", "decode_budget", "sources", "derivation_exceptions",
            "kda_slots_basis"}
    return tuple(f.name for f in fields(K3EngineProfile) if f.name not in skip)


# --------------------------------------------------------------------------- #
# Values shared by rows (each row still states its own source).               #
# --------------------------------------------------------------------------- #

#: The streamed cap the Blackwell rows ran under the retired memory tiers.
_INHERITED_STREAMED_CAP = 524_288
_SM103_GROUPED_CHUNK_ROWS = 65_536
_SM103_GROUPED_SOURCE = "SM103: 64K node rows per grouped GEMM"
# Single-node EP8 starts overlap at 8K TP-rounded node rows. At the
# streamed cap each half-wave contains 32K local rows, gathered into
# 256K node rows and split into four 64K fused calls per rank.
_B300_W8_STRIPE_THRESHOLD_ROWS = 8_192
# Multi-node Blackwell profiles retain the original padding allowance.
# Up to TP-1 extra rows above the aligned cap occupy one more TP group.
_BLACKWELL_STRIPE_THRESHOLD_ROWS = _INHERITED_STREAMED_CAP + K3_PROFILE_ATTENTION_GROUP_SIZE
_BLACKWELL_STRIPE_SOURCE = (
    "Derived from the inherited Blackwell streamed token cap plus one "
    "TP group for row alignment. The admission cap stays unchanged."
)
#: H200 streamed cap: far above the weight-stream crossover of the family
#: (compute hides the stream), and a size whose pass fits beside a prefix
#: pool. A larger pass buys no speed once compute is saturated.
_H200_STREAMED_CAP = 262_144
_H200_RESIDENT_CAP = 16_384
_H200_RESIDENT_CHUNK_ROWS = 2_048
_H200_GROUPED_CHUNK_ROWS = 32_768
_H200_STRIPE_THRESHOLD_ROWS = 524_288
_H200_PREFIX_POOL_BYTES = 40 * _GIB
_H200_STREAMED_WORKSPACE_BYTES = streamed_prefill_workspace_bytes(_H200_STREAMED_CAP)

_INHERITED_H200 = (
    "inherited from the h200 row (the value this machine ran under the "
    "retired memory tiers); provisional until measured on this machine"
)

# H20, 4 nodes x 8 (world 32), distributed host weights.
#
# KDA slots MEASURED 2026-10-29 (4-node world32 diagnostic run): the
# unsharded resident decode footprint was 71.7 GiB/rank (resident expert
# shard ~42 GiB + replicated latent projections 9.5 GiB + vocab 3.84 GiB +
# dense/KDA/skeleton ~15 GiB) and funded only four slots; TP8-sharded latent
# projections (-8.3 GiB) leave ~21 GiB of headroom against the ~84.6 GiB
# budget at frac 0.95. A 512-request batch prefilled in one wave and decoded
# in a single resident phase at 128 rows/node with 15.5 GiB of driver
# headroom after configure. Vocab-parallel stays off: on this topology it
# corrupted decode outputs (sub-project
# batchgen-k3-vocab-parallel-h20-corruption).
_H20_W32 = K3EngineProfile(
    family=MachineFamily.H20,
    num_nodes=4,
    shard_latent_projections=True,
    shard_vocab_parallel=False,
    kda_user_slots=128,
    kda_slots_basis=(
        "measured: 4-node world32 run 2026-10-29, 128 rows/node resident "
        "decode with 15.5 GiB driver headroom after configure"
    ),
    prefill_micro_batch_token_cap=16_384,
    resident_ep_prefill_token_cap=0,
    resident_prefill_chunk_rows=0,
    prefill_grouped_chunk_rows=2_048,
    prefill_collective_stripe_threshold_rows=32_768,
    prefix_pool_workspace_bytes=24 * _GIB,
    decode_budget=K3DecodeBudget(
        device_total_gib=89.05,
        gpu_memory_frac=0.95,
        non_slot_base_gib=63.0,
        prefill_non_expert_gib=21.4,
        graph_reserve_gib=2.0,
        full_length_tokens=4096,
        source=(
            "MEASURED 2026-10-29: 71.7 GiB unsharded decode residency, "
            "-8.3 GiB sharded latent -> ~63 GiB; prefill non-expert "
            "ESTIMATED as that residency minus the ~42 GiB resident shard"
        ),
    ),
    sources=MappingProxyType({
        "shard_latent_projections": "measured 2026-10-29: funds the 128-slot plan",
        "shard_vocab_parallel": (
            "measured 2026-10-29: vocab-parallel corrupts decode on this "
            "topology; off until that seam is fixed"
        ),
        "kda_user_slots": "measured 2026-10-29 (see kda_slots_basis)",
        "prefill_micro_batch_token_cap": "validated single-long-sequence guard",
        "resident_ep_prefill_token_cap": "0: resident-EP prefill is not planned on this topology",
        "resident_prefill_chunk_rows": "0: no resident-EP prefill planned",
        "prefill_grouped_chunk_rows": "validated 2K-row bound",
        "prefill_collective_stripe_threshold_rows": "validated 256-row stripe path above 32K rows",
        "prefix_pool_workspace_bytes": (
            "measured: full in-wave pool matrix on a 4-node serve group, "
            "workspace peak plateaus under 13.5 GiB; 24 GiB keeps >= 1.5x"
        ),
    }),
    derivation_exceptions=MappingProxyType({
        "prefill_micro_batch_token_cap": (
            "stream-bound: 16,384 rows sit just below the 17K-21K crossover "
            "of the distributed store; kept as the validated guard"
        ),
    }),
)

# H200, 2 nodes x 8 (world 16).
#
# KDA slots: TP8-sharded latent projections (-8.3 GiB/rank) plus the
# vocab-parallel embed/lm_head (-3.84 GiB/rank) fund 256 persistent slots per
# node: every request of the measured short-decode corpus is in flight from
# the first wave. The full-length solve (4,096 tokens) funds fewer; history
# (MEASURED 2026-09-05, world16 resident-EP decode): at 192 unsharded slots,
# parked prefilled sequences that GPU KV could not decode cut node throughput
# from 382 to 219 tok/s, which is why the solve is taken at full length.
_H200_W16_BUDGET = K3DecodeBudget(
    device_total_gib=139.81,
    gpu_memory_frac=0.97,
    non_slot_base_gib=106.6,
    prefill_non_expert_gib=39.96,
    graph_reserve_gib=2.0,
    full_length_tokens=4096,
    source=(
        "MEASURED 2026-09-05: non-slot base 119.66 GB unsharded at frac "
        "0.97, minus 8.3 + 3.84 GiB of sharding; prefill non-expert = "
        "42.91 GB in use at the first iteration of a streamed pass"
    ),
)

_H200_W16 = K3EngineProfile(
    family=MachineFamily.H200,
    num_nodes=2,
    shard_latent_projections=True,
    shard_vocab_parallel=True,
    kda_user_slots=256,
    kda_slots_basis=(
        "measured: 2-node world16 resident-EP decode with sharded latent and "
        "vocab, short-decode corpus fully admitted from the first wave"
    ),
    prefill_micro_batch_token_cap=_H200_STREAMED_CAP,
    resident_ep_prefill_token_cap=_H200_RESIDENT_CAP,
    resident_prefill_chunk_rows=_H200_RESIDENT_CHUNK_ROWS,
    prefill_grouped_chunk_rows=_H200_GROUPED_CHUNK_ROWS,
    prefill_collective_stripe_threshold_rows=_H200_STRIPE_THRESHOLD_ROWS,
    prefix_pool_workspace_bytes=_H200_STREAMED_WORKSPACE_BYTES,
    decode_budget=_H200_W16_BUDGET,
    sources=MappingProxyType({
        "shard_latent_projections": "measured: TP8-sharded latent validated on 2-node H200",
        "shard_vocab_parallel": "measured: vocab-parallel validated on 2-node H200",
        "kda_user_slots": "measured (see kda_slots_basis)",
        "prefill_micro_batch_token_cap": (
            "compute-saturated, not memory-maximal: several times the "
            "weight-stream crossover of the family, the size the Blackwell "
            "single-node work closed on; measured 2026-11-19 to fit"
        ),
        "resident_ep_prefill_token_cap": (
            "~25 GB beside the 84 GiB resident shard; the global FP32 MoE "
            "output alone is world x cap x hidden x 4 B = 7.5 GB at 16K"
        ),
        "resident_prefill_chunk_rows": (
            "measured probe: 2,048 rows is ~3-4 GiB of expert scratch against "
            "~18 GB free; the 256-row clamp cost 8x the grouped launches"
        ),
        "prefill_grouped_chunk_rows": "32K node rows: 16 grouped chunks per layer instead of 256",
        "prefill_collective_stripe_threshold_rows": (
            "one wide latent gather/reduce with the resident shard released"
        ),
        "prefix_pool_workspace_bytes": (
            "derived: one cap-sized pass at the measured bytes per row plus "
            "headroom (streamed_prefill_workspace_bytes); the pool takes the "
            "rest"
        ),
    }),
)

# H200, 4 nodes x 8 (world 32).
#
# MEASURED 2026-11-15 on a 4-node group (Kimi-K3.1-Pro, sharded latent and
# vocab): 42.47 GB in use before the first streamed pass; a 128-prompt batch
# of ~8K tokens prefilled and decoded; a 512-prompt batch ran out of memory
# with its micro-batches at 524,288 node rows. MEASURED 2026-11-19: 52.7 GiB
# in use after prefill configure; a 262,144-row pass fits as the first wave of
# a lifetime, but the next, pool-served wave ran out of memory against the
# 40 GiB workspace, which is why the workspace is derived from the cap. The decode side is not measured on this
# topology: the slot count is the two-node row's, and the non-slot base is
# that row's minus the half of the resident shard an EP32 rank no longer
# holds.
_H200_W32_BUDGET = K3DecodeBudget(
    device_total_gib=139.81,
    gpu_memory_frac=0.97,
    non_slot_base_gib=106.6 - (
        K3_GEOMETRY.resident_shard_bytes(16) - K3_GEOMETRY.resident_shard_bytes(32)
    ) / _GIB,
    prefill_non_expert_gib=52.73,
    graph_reserve_gib=2.0,
    full_length_tokens=4096,
    source=(
        "MEASURED 2026-11-19: 52.73 GiB in use after prefill configure on a "
        "4-node group; non-slot base ESTIMATED as the two-node base minus "
        "the EP16-to-EP32 resident shard difference"
    ),
)

_INHERITED_H200_W16 = (
    "inherited from the two-node h200 row; provisional until measured on "
    "four nodes"
)

_H200_W32 = K3EngineProfile(
    family=MachineFamily.H200,
    num_nodes=4,
    shard_latent_projections=True,
    shard_vocab_parallel=True,
    kda_user_slots=256,
    kda_slots_basis="inherited: " + _INHERITED_H200_W16,
    prefill_micro_batch_token_cap=_H200_STREAMED_CAP,
    resident_ep_prefill_token_cap=_H200_RESIDENT_CAP,
    resident_prefill_chunk_rows=_H200_RESIDENT_CHUNK_ROWS,
    prefill_grouped_chunk_rows=_H200_GROUPED_CHUNK_ROWS,
    prefill_collective_stripe_threshold_rows=_H200_STRIPE_THRESHOLD_ROWS,
    prefix_pool_workspace_bytes=_H200_STREAMED_WORKSPACE_BYTES,
    decode_budget=_H200_W32_BUDGET,
    sources=MappingProxyType({
        "shard_latent_projections": (
            "measured 2026-11-15: 4-node runs with sharded latent prefilled "
            "and decoded"
        ),
        "shard_vocab_parallel": "measured 2026-11-15: same runs, vocab-parallel on",
        "kda_user_slots": _INHERITED_H200_W16,
        "prefill_micro_batch_token_cap": (
            "compute-saturated, not memory-maximal: several times the "
            "weight-stream crossover of the family, the size the Blackwell "
            "single-node work closed on; measured 2026-11-19 to fit"
        ),
        "resident_ep_prefill_token_cap": _INHERITED_H200_W16,
        "resident_prefill_chunk_rows": _INHERITED_H200_W16,
        "prefill_grouped_chunk_rows": _INHERITED_H200_W16,
        "prefill_collective_stripe_threshold_rows": _INHERITED_H200_W16,
        "prefix_pool_workspace_bytes": (
            "derived: one cap-sized pass at the measured bytes per row plus "
            "headroom (streamed_prefill_workspace_bytes); the pool takes the "
            "rest"
        ),
    }),
)

# B300, 1 node x 8 (world 8): the whole EP8 expert set resident on one node.
#
# KDA slots (PROVISIONAL, kv-solve): MEASURED 2026-11-09 on the single-node
# deployment at frac 0.85 with 273 physical slots (256 user + 1 graph
# scratch + 16 prefix segments): device total 267.68 GiB, 208.13 GiB in use
# after decode configure (199.80 GiB allocated: resident EP shard 168.39 GiB,
# decode parameters 16.06 GiB, KDA state 273 x 53.57 MiB = 14.28 GiB). The
# non-slot base is 208.13 - 14.28 = 193.85 GiB. At frac 0.95 the budget is
# 254.30 GiB; minus the base, a 2 GiB graph reserve and 17 non-user slots
# (0.89 GiB), 57.56 GiB remain for user slots and GPU KV. One sequence held
# to 4,096 tokens costs 53.57 MiB of KDA state + 4,096 x 27,648 B of MLA KV
# = 0.1578 GiB, so S = 57.56 / 0.1578 = 364.8; the largest TP-size multiple
# below it is 360. A K3.1 run at frac 0.95 peaked at 254.65 GiB in use
# (2026-11-10), so the 0.95 budget leaves ~13 GiB of the device untouched.
# The streamed token cap keeps the value validated under the prior memory
# model; streamed waves prefilled without running out of memory. The base
# measurement predates the custom AR decode TP-sum transport (default-ON);
# its exact per-rank device bytes are added to the non-slot base below.
#: The decode-configure base measurement ran under the NCCL-only transport;
#: the default-ON custom AR transport adds its exact per-rank device bytes
#: on top for the layout that runs it (W8).
_SINGLE_NODE_NCCL_NON_SLOT_BASE_GIB = 208.13 - 273 * K3_GEOMETRY.kda_slot_bytes / _GIB

_SINGLE_NODE_DECODE_BUDGET = K3DecodeBudget(
    transport_gib=decode_custom_allreduce_device_gib(),
    device_total_gib=267.68,
    gpu_memory_frac=0.95,
    non_slot_base_gib=(
        _SINGLE_NODE_NCCL_NON_SLOT_BASE_GIB + decode_custom_allreduce_device_gib()
    ),
    prefill_non_expert_gib=39.96,  # reference prefill residency with 273 physical slots
    graph_reserve_gib=2.0,
    full_length_tokens=4096,
    source=(
        "MEASURED decode configure under the NCCL transport "
        "(see the row comment) plus DERIVED custom AR device bytes "
        "(decode_custom_allreduce_device_gib: the default-ON decode "
        "TP-sum transport allocates them at decode configure); "
        "prefill non-expert ESTIMATED as the reference first-iteration "
        "use plus the extra KDA slots of this row"
    ),
)

_SINGLE_NODE_REFERENCE_SLOTS = (
    solve_kda_user_slots(_SINGLE_NODE_DECODE_BUDGET, extra_physical_slots=17)
    // K3_PROFILE_ATTENTION_GROUP_SIZE * K3_PROFILE_ATTENTION_GROUP_SIZE
)

_B300_W8 = K3EngineProfile(
    family=MachineFamily.B300,
    num_nodes=1,
    shard_latent_projections=True,
    shard_vocab_parallel=True,
    kda_user_slots=_SINGLE_NODE_REFERENCE_SLOTS,
    kda_slots_basis="kv-solve",
    prefill_micro_batch_token_cap=_INHERITED_STREAMED_CAP,
    resident_ep_prefill_token_cap=_H200_RESIDENT_CAP,
    resident_prefill_chunk_rows=_H200_RESIDENT_CHUNK_ROWS,
    prefill_grouped_chunk_rows=_SM103_GROUPED_CHUNK_ROWS,
    prefill_collective_stripe_threshold_rows=_B300_W8_STRIPE_THRESHOLD_ROWS,
    prefix_pool_workspace_bytes=streamed_prefill_workspace_bytes(
        _INHERITED_STREAMED_CAP
    ),
    decode_budget=replace(
        _SINGLE_NODE_DECODE_BUDGET,
        prefill_non_expert_gib=(
            _SINGLE_NODE_DECODE_BUDGET.prefill_non_expert_gib
            + (K3_GEOMETRY.kda_null_slot_bytes + 4 * (_SINGLE_NODE_REFERENCE_SLOTS + 17)) / _GIB
            + (_SINGLE_NODE_REFERENCE_SLOTS + 17 - 273) * K3_GEOMETRY.kda_slot_bytes / _GIB
        ),
    ),
    sources=MappingProxyType({
        "shard_latent_projections": (
            "measured 2026-11-09/10: single-node runs with sharded latent "
            "passed the accuracy gate"
        ),
        "shard_vocab_parallel": "measured 2026-11-09/10: same runs, vocab-parallel on",
        "kda_user_slots": "provisional kv-solve on measured memory (see the row comment)",
        "prefill_micro_batch_token_cap": (
            _INHERITED_H200 + "; 448K-token streamed waves ran 2026-11-10"
        ),
        "resident_ep_prefill_token_cap": _INHERITED_H200,
        "resident_prefill_chunk_rows": _INHERITED_H200,
        "prefill_grouped_chunk_rows": _SM103_GROUPED_SOURCE,
        "prefill_collective_stripe_threshold_rows": (
            "Single-node EP8 overlap policy: two balanced stripes from "
            "8192 node rows."
        ),
        "prefix_pool_workspace_bytes": (
            "derived: streamed_prefill_workspace_bytes(524_288) so the "
            "prefix pool leaves headroom for a cap-sized pooled prefill wave"
        ),
    }),
)

# B300, 2 nodes x 8 (world 16). Attention stays TP8; only the resident
# expert shard is halved. Adjust the measured single-node non-slot base by
# the shard difference, as H200 W32 does from W16. The rest of the per-rank
# decode footprint, including collectives, is provisional on two-node B300.
_B300_W16_DECODE_BUDGET = replace(
    _B300_W8.decode_budget,
    transport_gib=0.0,
    device_total_gib=275_040 / 1024,
    # From the NCCL-transport base: --decode-custom-allreduce is refused by
    # name at world 16, so its device bytes are not part of this rank's base.
    non_slot_base_gib=_SINGLE_NODE_NCCL_NON_SLOT_BASE_GIB - (
        K3_GEOMETRY.resident_shard_bytes(8) - K3_GEOMETRY.resident_shard_bytes(16)
    ) / _GIB,
    source=(
        "MEASURED: B300 device total = gate-verified 275,040 MiB / 1024; "
        "memory fraction = 0.95 as on single-node B300. "
        "DERIVED: non-slot base = measured B300 W8 NCCL-transport base minus "
        "(resident_shard_bytes(8) - resident_shard_bytes(16)) / GiB "
        "(the custom AR transport is refused at world 16, so its device "
        "bytes are excluded), "
        "as in the H200 W16-to-W32 adjustment; non-expert decode residency "
        "including collectives is inherited-provisional from B300 W8. "
        "INHERITED-PROVISIONAL: graph reserve and full-length target from "
        "B300 W8 and two-node H200. Prefill non-expert = B300 W8 estimate "
        "(two-node H200 first-iteration use adjusted for KDA slots) plus "
        "(B300 W16 user slots - B300 W8 user slots) * kda_slot_bytes / GiB."
    ),
)
# kv-solve on the provisional W16 budget oversubscribed slots and OOMed
# during two-node startup when combined with the bucket ladder and decode KV
# pool. Until a dedicated two-node residency measurement feeds a calibrated
# budget, take the W8 slot count by dominance: every W8 consumer coexists
# with the full 1-node expert shard, while W16 halves that shard per rank,
# giving strictly more headroom at W16.
_B300_W16_KDA_USER_SLOTS = _B300_W8.kda_user_slots

_INHERITED_B300_W8 = (
    "inherited-provisional from the single-node b300 row; the two-node "
    "h200 row and its four-node counterpart keep this per-rank setting "
    "when the EP world changes"
)

_B300_W16 = K3EngineProfile(
    family=MachineFamily.B300,
    num_nodes=2,
    shard_latent_projections=_B300_W8.shard_latent_projections,
    shard_vocab_parallel=_B300_W8.shard_vocab_parallel,
    kda_user_slots=_B300_W16_KDA_USER_SLOTS,
    kda_slots_basis=(
        "measured: dominance over the W8 lifetime - that count's whole "
        "consumer set coexisted on this GPU with twice the expert shard "
        "(the first two-node lifetime refuted kv-solve on the provisional "
        "budget; see batchgen-k31-b300x16-planner-profile)"
    ),
    prefill_micro_batch_token_cap=_B300_W8.prefill_micro_batch_token_cap,
    resident_ep_prefill_token_cap=_B300_W8.resident_ep_prefill_token_cap,
    resident_prefill_chunk_rows=_B300_W8.resident_prefill_chunk_rows,
    prefill_grouped_chunk_rows=_B300_W8.prefill_grouped_chunk_rows,
    prefill_collective_stripe_threshold_rows=_BLACKWELL_STRIPE_THRESHOLD_ROWS,
    prefix_pool_workspace_bytes=streamed_prefill_workspace_bytes(
        _B300_W8.prefill_micro_batch_token_cap
    ),
    decode_budget=replace(
        _B300_W16_DECODE_BUDGET,
        prefill_non_expert_gib=_B300_W8.decode_budget.prefill_non_expert_gib + (
            (_B300_W16_KDA_USER_SLOTS - _B300_W8.kda_user_slots)
            * K3_GEOMETRY.kda_indexed_slot_bytes / _GIB
        ),
    ),
    sources=MappingProxyType({
        "shard_latent_projections": (
            "inherited-provisional: keep the measured B300 W8 TP8 latent "
            "projection sharding, as on two-node H200; MLA KV latents "
            "remain replicated per rank (K3Geometry.kv_bytes_per_token)"
        ),
        "shard_vocab_parallel": (
            "inherited-provisional: keep the measured B300 W8 vocab-parallel "
            "layout, as on two-node H200"
        ),
        "kda_user_slots": (
            "derived: floor(solve_kda_user_slots(decode_budget, "
            "extra_physical_slots=1 + 16) / TP8) * TP8; provisional "
            "on the inherited decode overhead (see decode_budget.source)"
        ),
        "prefill_micro_batch_token_cap": _INHERITED_B300_W8,
        "resident_ep_prefill_token_cap": _INHERITED_B300_W8,
        "resident_prefill_chunk_rows": _INHERITED_B300_W8,
        "prefill_grouped_chunk_rows": _INHERITED_B300_W8,
        "prefill_collective_stripe_threshold_rows": _BLACKWELL_STRIPE_SOURCE,
        "prefix_pool_workspace_bytes": (
            "derived: int(streamed cap * activation bytes per row + "
            "headroom bytes) via streamed_prefill_workspace_bytes, as on "
            "two-node H200; activation cost and headroom inherited-provisional "
            "on B300"
        ),
    }),
)

# GB300, 2 trays x 4 GPUs in one NVLink domain (world 8). One tray cannot
# hold the routed expert set, so the single-tray topology has no row.
# Every value is the one this machine ran under the retired memory tiers;
# nothing on this row is measured yet.
_GB300_W8 = K3EngineProfile(
    family=MachineFamily.GB300,
    num_nodes=2,
    shard_latent_projections=True,
    shard_vocab_parallel=True,
    kda_user_slots=256,
    kda_slots_basis="inherited: " + _INHERITED_H200,
    prefill_micro_batch_token_cap=_INHERITED_STREAMED_CAP,
    resident_ep_prefill_token_cap=_H200_RESIDENT_CAP,
    resident_prefill_chunk_rows=_H200_RESIDENT_CHUNK_ROWS,
    prefill_grouped_chunk_rows=_SM103_GROUPED_CHUNK_ROWS,
    prefill_collective_stripe_threshold_rows=_BLACKWELL_STRIPE_THRESHOLD_ROWS,
    prefix_pool_workspace_bytes=_H200_PREFIX_POOL_BYTES,
    decode_budget=K3DecodeBudget(
        device_total_gib=277.5,
        gpu_memory_frac=0.95,
        non_slot_base_gib=193.85,
        prefill_non_expert_gib=39.96,
        graph_reserve_gib=2.0,
        full_length_tokens=4096,
        source="ESTIMATED: the B300 single-node base (same EP8 shard and layout)",
    ),
    sources=MappingProxyType({
        name: (
            _BLACKWELL_STRIPE_SOURCE
            if name == "prefill_collective_stripe_threshold_rows"
            else _SM103_GROUPED_SOURCE if name == "prefill_grouped_chunk_rows"
            else _INHERITED_H200
        )
        for name in (
            "shard_latent_projections",
            "shard_vocab_parallel",
            "kda_user_slots",
            "prefill_micro_batch_token_cap",
            "resident_ep_prefill_token_cap",
            "resident_prefill_chunk_rows",
            "prefill_grouped_chunk_rows",
            "prefill_collective_stripe_threshold_rows",
            "prefix_pool_workspace_bytes",
        )
    }),
    derivation_exceptions=MappingProxyType({
        "prefix_pool_workspace_bytes": (
            "tracked: smaller than one cap-sized pass at the measured bytes "
            "per row (streamed_prefill_workspace_bytes); the H200 rows were "
            "re-derived after a pool-served wave ran out of memory, this "
            "machine keeps its value until measured there"
        ),
    }),
)

K3_PROFILES: Mapping[tuple[MachineFamily, int], K3EngineProfile] = MappingProxyType({
    (row.family, row.world_size): row
    for row in (_H20_W32, _H200_W16, _H200_W32, _B300_W8, _B300_W16, _GB300_W8)
})


def k3_engine_profile(family: MachineFamily, world_size: int) -> K3EngineProfile:
    """The K3 TP8 profile row of ``family`` at ``world_size`` GPUs.

    Raises ``UnsupportedK3TopologyError`` for a pair without a row.
    """
    row = K3_PROFILES.get((MachineFamily(family), int(world_size)))
    if row is None:
        supported = ", ".join(
            f"{fam.value} x {world}" for fam, world in sorted(
                K3_PROFILES, key=lambda key: (key[0].value, key[1]))
        )
        raise UnsupportedK3TopologyError(
            f"no K3 TP8 profile for machine family {MachineFamily(family).value!r} "
            f"at world_size={int(world_size)}; supported: {supported}"
        )
    return row


# Kimi-Linear-48B in-wave prefix-pool reserve at attention TP8. The 48B runs
# the same resident head-parallel KDA and NoPE-MLA seams as K3 with identical
# per-head widths and strictly smaller temporaries (27 vs 93 layers, resident
# experts), so the K3 reserve of the same machine bounds it. The h20 row was
# validated live on a 2x8 serve group (full in-wave pool + trajectory
# materialization matrix, zero out-of-memory, exact per-wave token
# accounting). The Blackwell rows carry the value they ran under the retired
# memory tiers and are provisional.
KL48_PREFIX_POOL_WORKSPACE_BYTES: Mapping[MachineFamily, int] = MappingProxyType({
    MachineFamily.H20: 24 * _GIB,
    MachineFamily.H200: 40 * _GIB,
    MachineFamily.B200: 40 * _GIB,
    MachineFamily.B300: 40 * _GIB,
    MachineFamily.GB300: 40 * _GIB,
})
