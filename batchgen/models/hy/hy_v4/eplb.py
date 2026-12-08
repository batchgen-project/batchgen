"""Opt-in fixed decode Expert Parallel Load Balancing (EPLB) for HY4-A49B.

Fixed EPLB keeps each rank's canonical routed experts in physical slots
``0 .. base_experts_per_rank - 1`` (so prefill ``ResidentEPMoELayer`` borrows
zero-copy views ``w13[:base]`` / ``w2[:base]`` with zero extra host-store or
prefill changes) and adds optional redundant hot-expert replicas in slots
``base .. slots_per_rank - 1`` populated once at startup via GPU-to-GPU P2P.

At decode time, every token routed to a replicated logical expert ``e`` with
``R_e`` replicas across the EP world is deterministically owned by the single
rank whose ``replica_rank[e] == token_idx % R_e``. This requires zero host
synchronization, is 100% CUDA-graph safe, and preserves exact token-expert
ownership equivalence with canonical EP (decode outputs match canonical EP up
to BF16 collective summation order).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence, Tuple

import torch
import torch.distributed as dist

SCHEMA_VERSION = 1
DEFAULT_BUNDLED_MAP_NAME = "hy4_eplb_ep32_s10.json"


@dataclass(frozen=True)
class HyV4FixedEPLBPlan:
    """Validated static decode expert placement and replication table."""

    schema_version: int
    model_type: str
    first_k_dense_replace: int
    num_moe_layers: int
    num_logical_experts: int
    world_size: int
    base_experts_per_rank: int
    slots_per_rank: int
    # layers[moe_layer_idx][rank][slot] -> logical expert id in [0, num_logical_experts)
    layers: Tuple[Tuple[Tuple[int, ...], ...], ...]
    source: str = "<in-memory>"

    @property
    def extra_slots_per_rank(self) -> int:
        return self.slots_per_rank - self.base_experts_per_rank

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "model_type": self.model_type,
            "first_k_dense_replace": self.first_k_dense_replace,
            "num_moe_layers": self.num_moe_layers,
            "num_logical_experts": self.num_logical_experts,
            "world_size": self.world_size,
            "base_experts_per_rank": self.base_experts_per_rank,
            "slots_per_rank": self.slots_per_rank,
            "layers": [[list(slots) for slots in ranks] for ranks in self.layers],
        }

    def canonical_digest(self) -> bytes:
        """Return a deterministic 32-byte SHA-256 digest of the plan contents."""
        payload = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).digest()

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), separators=(",", ":")) + "\n",
            encoding="utf-8",
        )


def bundled_eplb_map_path() -> Path:
    return Path(__file__).resolve().parent / "assets" / DEFAULT_BUNDLED_MAP_NAME


def validate_fixed_eplb_plan(
    plan: HyV4FixedEPLBPlan,
    *,
    num_hidden_layers: int,
    first_k_dense_replace: int,
    num_logical_experts: int,
    world_size: int,
) -> None:
    """Fail-closed validation of a fixed EPLB plan against model and world dims."""
    if plan.schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"HY4 fixed EPLB map {plan.source}: unsupported schema_version="
            f"{plan.schema_version!r}, expected {SCHEMA_VERSION}"
        )
    if plan.model_type not in ("hy_v4", "hy_v4_vl"):
        raise ValueError(
            f"HY4 fixed EPLB map {plan.source}: unsupported model_type={plan.model_type!r}"
        )
    expected_moe_layers = num_hidden_layers - first_k_dense_replace
    if plan.first_k_dense_replace != first_k_dense_replace:
        raise ValueError(
            f"HY4 fixed EPLB map {plan.source}: first_k_dense_replace="
            f"{plan.first_k_dense_replace} != {first_k_dense_replace}"
        )
    if plan.num_moe_layers != expected_moe_layers or len(plan.layers) != expected_moe_layers:
        raise ValueError(
            f"HY4 fixed EPLB map {plan.source}: num_moe_layers={plan.num_moe_layers} "
            f"(len={len(plan.layers)}) != {expected_moe_layers}"
        )
    if plan.num_logical_experts != num_logical_experts:
        raise ValueError(
            f"HY4 fixed EPLB map {plan.source}: num_logical_experts="
            f"{plan.num_logical_experts} != {num_logical_experts}"
        )
    if plan.world_size != world_size:
        raise ValueError(
            f"HY4 fixed EPLB map {plan.source}: world_size={plan.world_size} != {world_size}"
        )
    if world_size <= 0 or num_logical_experts % world_size != 0:
        raise ValueError(
            f"HY4 fixed EPLB requires num_logical_experts={num_logical_experts} "
            f"divisible by world_size={world_size}"
        )
    base = num_logical_experts // world_size
    if plan.base_experts_per_rank != base:
        raise ValueError(
            f"HY4 fixed EPLB map {plan.source}: base_experts_per_rank="
            f"{plan.base_experts_per_rank} != {base}"
        )
    if plan.slots_per_rank < base or plan.slots_per_rank > 32:
        raise ValueError(
            f"HY4 fixed EPLB map {plan.source}: slots_per_rank={plan.slots_per_rank} "
            f"must be in [{base}, 32]"
        )

    for layer_idx, rank_table in enumerate(plan.layers):
        if len(rank_table) != world_size:
            raise ValueError(
                f"HY4 fixed EPLB map {plan.source} layer {layer_idx}: "
                f"expected {world_size} ranks, got {len(rank_table)}"
            )
        seen_global = [0] * num_logical_experts
        for r, slots in enumerate(rank_table):
            if len(slots) != plan.slots_per_rank:
                raise ValueError(
                    f"HY4 fixed EPLB map {plan.source} layer {layer_idx} rank {r}: "
                    f"expected {plan.slots_per_rank} slots, got {len(slots)}"
                )
            canonical = tuple(range(r * base, (r + 1) * base))
            if tuple(slots[:base]) != canonical:
                raise ValueError(
                    f"HY4 fixed EPLB map {plan.source} layer {layer_idx} rank {r}: "
                    f"slots 0..{base - 1} must keep canonical experts {canonical}, "
                    f"got {tuple(slots[:base])}"
                )
            if len(set(slots)) != len(slots):
                raise ValueError(
                    f"HY4 fixed EPLB map {plan.source} layer {layer_idx} rank {r}: "
                    f"duplicate expert id in slots {slots}"
                )
            for e in slots:
                if not isinstance(e, int) or isinstance(e, bool) or not 0 <= e < num_logical_experts:
                    raise ValueError(
                        f"HY4 fixed EPLB map {plan.source} layer {layer_idx} rank {r}: "
                        f"invalid logical expert id {e!r}"
                    )
                seen_global[e] += 1
        missing = [e for e, c in enumerate(seen_global) if c == 0]
        if missing:
            raise ValueError(
                f"HY4 fixed EPLB map {plan.source} layer {layer_idx}: "
                f"uncovered logical experts (first: {missing[:5]})"
            )


def load_fixed_eplb_plan(
    map_path: str | Path | None,
    *,
    num_hidden_layers: int,
    first_k_dense_replace: int,
    num_logical_experts: int,
    world_size: int,
) -> HyV4FixedEPLBPlan:
    """Load and strictly validate a fixed EPLB map JSON file."""
    if map_path is None:
        candidate = bundled_eplb_map_path()
        if not candidate.is_file():
            raise ValueError(
                "--decode-eplb-mode fixed requires --decode-eplb-map <path> "
                f"(no bundled HY4 EPLB map found at {candidate})"
            )
        resolved = candidate
    else:
        resolved = Path(map_path)
        if not resolved.is_file():
            raise FileNotFoundError(
                f"HY4 fixed EPLB map file does not exist: {resolved}"
            )
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"HY4 fixed EPLB map {resolved} must be a JSON object")
    required = (
        "schema_version",
        "model_type",
        "first_k_dense_replace",
        "num_moe_layers",
        "num_logical_experts",
        "world_size",
        "base_experts_per_rank",
        "slots_per_rank",
        "layers",
    )
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(f"HY4 fixed EPLB map {resolved} missing keys: {missing}")
    def _require_strict_int(val: object, field: str) -> int:
        if type(val) is not int:
            raise ValueError(
                f"HY4 fixed EPLB map {resolved}: {field} must be a JSON integer, "
                f"got {type(val).__name__} ({val!r})"
            )
        return val

    raw_layers = raw["layers"]
    if not isinstance(raw_layers, list):
        raise ValueError(
            f"HY4 fixed EPLB map {resolved}: layers must be a JSON array"
        )
    parsed_layers = []
    for l_idx, rank_table in enumerate(raw_layers):
        if not isinstance(rank_table, list):
            raise ValueError(
                f"HY4 fixed EPLB map {resolved} layer {l_idx}: must be a JSON array"
            )
        parsed_ranks = []
        for r_idx, slots in enumerate(rank_table):
            if not isinstance(slots, list):
                raise ValueError(
                    f"HY4 fixed EPLB map {resolved} layer {l_idx} rank {r_idx}: "
                    "must be a JSON array"
                )
            parsed_ranks.append(
                tuple(
                    _require_strict_int(e, f"layers[{l_idx}][{r_idx}][{s_idx}]")
                    for s_idx, e in enumerate(slots)
                )
            )
        parsed_layers.append(tuple(parsed_ranks))
    layers = tuple(parsed_layers)
    model_type = raw["model_type"]
    if not isinstance(model_type, str):
        raise ValueError(
            f"HY4 fixed EPLB map {resolved}: model_type must be a string, "
            f"got {type(model_type).__name__}"
        )
    plan = HyV4FixedEPLBPlan(
        schema_version=_require_strict_int(raw["schema_version"], "schema_version"),
        model_type=model_type,
        first_k_dense_replace=_require_strict_int(
            raw["first_k_dense_replace"], "first_k_dense_replace"
        ),
        num_moe_layers=_require_strict_int(raw["num_moe_layers"], "num_moe_layers"),
        num_logical_experts=_require_strict_int(
            raw["num_logical_experts"], "num_logical_experts"
        ),
        world_size=_require_strict_int(raw["world_size"], "world_size"),
        base_experts_per_rank=_require_strict_int(
            raw["base_experts_per_rank"], "base_experts_per_rank"
        ),
        slots_per_rank=_require_strict_int(raw["slots_per_rank"], "slots_per_rank"),
        layers=layers,
        source=str(resolved),
    )
    validate_fixed_eplb_plan(
        plan,
        num_hidden_layers=num_hidden_layers,
        first_k_dense_replace=first_k_dense_replace,
        num_logical_experts=num_logical_experts,
        world_size=world_size,
    )
    return plan


def build_fixed_eplb_plan(
    histograms: Sequence[Sequence[float]],
    *,
    world_size: int = 32,
    extra_slots_per_rank: int = 2,
    first_k_dense_replace: int = 1,
    model_type: str = "hy_v4",
    tp_size: int = 8,
) -> HyV4FixedEPLBPlan:
    """Build a canonical-preserving minimax-load fixed EPLB plan from routing counts.

    Each rank keeps its canonical experts in slots ``0 .. base - 1``. The
    ``world_size * extra_slots_per_rank`` extra slots per layer are greedily
    assigned to replicate the hottest expert on the currently heaviest rank
    onto the currently lightest eligible rank (preferring a different TP node
    when loads are tied) so both global and intra-node straggler skew collapse.
    """
    num_moe_layers = len(histograms)
    if num_moe_layers == 0:
        raise ValueError("histograms must contain at least one MoE layer")
    num_logical_experts = len(histograms[0])
    if world_size <= 0 or num_logical_experts % world_size != 0:
        raise ValueError(
            f"num_logical_experts={num_logical_experts} must be divisible by world_size={world_size}"
        )
    if extra_slots_per_rank < 0:
        raise ValueError("extra_slots_per_rank must be non-negative")
    base = num_logical_experts // world_size
    slots_per_rank = base + extra_slots_per_rank
    if slots_per_rank > 32:
        raise ValueError(f"slots_per_rank={slots_per_rank} exceeds max 32")

    all_layers = []
    for layer_idx, raw_counts in enumerate(histograms):
        if len(raw_counts) != num_logical_experts:
            raise ValueError(
                f"layer {layer_idx} has {len(raw_counts)} experts, expected {num_logical_experts}"
            )
        counts = [max(0.0, float(c)) for c in raw_counts]
        rank_slots = [list(range(r * base, (r + 1) * base)) for r in range(world_size)]
        replicas = [1] * num_logical_experts

        def _rank_load(r: int) -> float:
            return sum(counts[e] / replicas[e] for e in rank_slots[r])

        total_extra = world_size * extra_slots_per_rank
        for _ in range(total_extra):
            # Pick the heaviest rank whose experts can still be replicated onto
            # at least one rank with free capacity that does not already hold it.
            rank_loads = [_rank_load(r) for r in range(world_size)]
            best_choice = None
            for src_r in sorted(range(world_size), key=lambda r: (-rank_loads[r], r)):
                # Candidate experts on the heaviest rank, ordered by per-replica load.
                candidates = sorted(
                    rank_slots[src_r],
                    key=lambda e: (-(counts[e] / replicas[e]), e),
                )
                for exp in candidates:
                    # Eligible destination ranks: have free slot and do not hold exp.
                    elig = [
                        dst_r for dst_r in range(world_size)
                        if len(rank_slots[dst_r]) < slots_per_rank
                        and exp not in rank_slots[dst_r]
                    ]
                    if not elig:
                        continue
                    # Pick destination rank minimizing resulting post-placement load,
                    # breaking ties toward a different TP group / lower load.
                    src_node = src_r // max(1, tp_size)
                    new_per_rep = counts[exp] / (replicas[exp] + 1)
                    dst_r = min(
                        elig,
                        key=lambda r: (
                            rank_loads[r] + new_per_rep,
                            1 if (r // max(1, tp_size)) == src_node else 0,
                            r,
                        ),
                    )
                    best_choice = (exp, dst_r)
                    break
                if best_choice is not None:
                    break
            if best_choice is None:
                break
            exp, dst_r = best_choice
            rank_slots[dst_r].append(exp)
            replicas[exp] += 1

        all_layers.append(tuple(tuple(slots) for slots in rank_slots))

    plan = HyV4FixedEPLBPlan(
        schema_version=SCHEMA_VERSION,
        model_type=model_type,
        first_k_dense_replace=first_k_dense_replace,
        num_moe_layers=num_moe_layers,
        num_logical_experts=num_logical_experts,
        world_size=world_size,
        base_experts_per_rank=base,
        slots_per_rank=slots_per_rank,
        layers=tuple(all_layers),
        source="<built>",
    )
    validate_fixed_eplb_plan(
        plan,
        num_hidden_layers=num_moe_layers + first_k_dense_replace,
        first_k_dense_replace=first_k_dense_replace,
        num_logical_experts=num_logical_experts,
        world_size=world_size,
    )
    return plan


def build_rank_eplb_tables(
    plan: HyV4FixedEPLBPlan,
    rank: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build per-layer device lookup tables for ``rank``.

    Returns ``(local_slot, replica_count, replica_rank)``, each shaped
    ``[num_moe_layers, num_logical_experts]`` with dtype ``torch.int32``:
      - ``local_slot[l, e]``: slot index ``0..slots_per_rank-1`` if ``rank``
        holds logical expert ``e``, else ``-1``.
      - ``replica_count[l, e]``: total replicas ``R_e >= 1`` of ``e`` in layer ``l``.
      - ``replica_rank[l, e]``: deterministic replica index ``0..R_e-1`` owned by
        ``rank`` (ordered by ascending EP rank), or ``-1`` if not held by ``rank``.
    """
    if not 0 <= rank < plan.world_size:
        raise ValueError(f"rank={rank} out of range for world_size={plan.world_size}")
    num_l = plan.num_moe_layers
    num_e = plan.num_logical_experts
    local_slot = torch.full((num_l, num_e), -1, dtype=torch.int32)
    replica_count = torch.zeros((num_l, num_e), dtype=torch.int32)
    replica_rank = torch.full((num_l, num_e), -1, dtype=torch.int32)

    for l_idx, rank_table in enumerate(plan.layers):
        owners: list[list[int]] = [[] for _ in range(num_e)]
        for r, slots in enumerate(rank_table):
            for slot_idx, e in enumerate(slots):
                owners[e].append(r)
                if r == rank:
                    local_slot[l_idx, e] = slot_idx
        for e in range(num_e):
            rc = len(owners[e])
            replica_count[l_idx, e] = rc
            if local_slot[l_idx, e] >= 0:
                replica_rank[l_idx, e] = owners[e].index(rank)

    return (
        local_slot.to(device=device, non_blocking=True),
        replica_count.to(device=device, non_blocking=True),
        replica_rank.to(device=device, non_blocking=True),
    )


def _same_torch_device(actual: torch.device, expected: torch.device) -> bool:
    if actual == expected:
        return True
    return actual.type == expected.type and (
        actual.index is None or expected.index is None
    )


def validate_rank_eplb_tables(
    eplb_tables: object,
    eplb_shards: object,
    *,
    first_k_dense_replace: int,
    num_hidden_layers: int,
    num_logical_experts: int,
    device: torch.device,
    plan: HyV4FixedEPLBPlan | None = None,
    rank: int | None = None,
    context: str = "HY4 fixed EPLB",
) -> None:
    """Fail-closed invariant check for per-rank device EPLB tables and shards.

    Verifies all three lookup tables ``(local_slot, replica_count, replica_rank)``
    match ``(num_moe_layers, num_logical_experts)``, ``torch.int32``, ``device``,
    and contiguity, and guarantees kernel safety and slot-assignment invariants:
      - ``replica_count >= 1`` everywhere (no modulo-by-zero in Triton kernels)
      - ``-1 <= local_slot < slots_per_rank`` per MoE layer
      - Bijective local slot coverage: on every MoE layer, the assigned non-negative
        ``local_slot`` entries cover ``0 .. slots_per_rank - 1`` exactly once (rejects
        empty/all-``-1`` tables and duplicate physical slot assignments)
      - ``(local_slot >= 0) == (replica_rank >= 0)`` and ``replica_rank < replica_count``
      - ``eplb_shards`` covers every MoE layer with matching ``(w13, w2)`` slot counts
        on ``device``
      - When ``plan`` and ``rank`` are provided, verifies exact equality against
        ``build_rank_eplb_tables(plan, rank, device)``.
    """
    if not (isinstance(eplb_tables, tuple) and len(eplb_tables) == 3):
        raise ValueError(
            f"{context}: eplb_tables must be a 3-tuple "
            "(local_slot, replica_count, replica_rank)"
        )
    if not isinstance(eplb_shards, dict):
        raise ValueError(f"{context}: eplb_shards must be a dict mapping layer_idx -> (w13, w2)")

    first_moe = int(first_k_dense_replace)
    num_layers = int(num_hidden_layers)
    num_moe = num_layers - first_moe
    num_e = int(num_logical_experts)
    expected_device = torch.device(device)
    expected_shape = (num_moe, num_e)

    table_names = ("local_slot", "replica_count", "replica_rank")
    for name, tbl in zip(table_names, eplb_tables, strict=True):
        if not isinstance(tbl, torch.Tensor):
            raise TypeError(f"{context}: {name} must be a torch.Tensor, got {type(tbl).__name__}")
        if tuple(tbl.shape) != expected_shape:
            raise ValueError(
                f"{context}: {name} has shape {tuple(tbl.shape)}, expected {expected_shape}"
            )
        if tbl.dtype != torch.int32:
            raise ValueError(f"{context}: {name} has dtype {tbl.dtype}, expected torch.int32")
        if not _same_torch_device(tbl.device, expected_device):
            raise ValueError(
                f"{context}: {name} is on device {tbl.device}, expected {expected_device}"
            )
        if not tbl.is_contiguous():
            raise ValueError(f"{context}: {name} must be contiguous")

    local_slot_tbl, replica_count_tbl, replica_rank_tbl = eplb_tables
    if not bool((replica_count_tbl >= 1).all().item()):
        raise ValueError(f"{context}: replica_count must be >= 1 for every layer and expert")
    if not bool(((local_slot_tbl >= 0) == (replica_rank_tbl >= 0)).all().item()):
        raise ValueError(
            f"{context}: local_slot >= 0 must agree with replica_rank >= 0 for every entry"
        )
    if not bool(((replica_rank_tbl >= -1) & (replica_rank_tbl < replica_count_tbl)).all().item()):
        raise ValueError(
            f"{context}: replica_rank must satisfy -1 <= replica_rank < replica_count"
        )
    if not bool((local_slot_tbl >= -1).all().item()):
        raise ValueError(f"{context}: local_slot must be >= -1 for every entry")

    expected_layers = set(range(first_moe, num_layers))
    missing_layers = sorted(expected_layers - set(eplb_shards.keys()))
    if missing_layers:
        raise ValueError(
            f"{context}: eplb_shards missing MoE layers "
            f"{missing_layers[:5]} (total missing={len(missing_layers)})"
        )
    for l_idx in sorted(expected_layers):
        pair = eplb_shards[l_idx]
        if not (isinstance(pair, tuple) and len(pair) == 2):
            raise ValueError(f"{context}: layer {l_idx} eplb_shards entry must be (w13, w2)")
        w13_e, w2_e = pair
        if not (isinstance(w13_e, torch.Tensor) and isinstance(w2_e, torch.Tensor)):
            raise TypeError(f"{context}: layer {l_idx} eplb_shards must contain torch.Tensors")
        if not (_same_torch_device(w13_e.device, expected_device) and _same_torch_device(w2_e.device, expected_device)):
            raise ValueError(
                f"{context}: layer {l_idx} EPLB shards on ({w13_e.device}, {w2_e.device}), "
                f"expected {expected_device}"
            )
        if w13_e.shape[0] != w2_e.shape[0] or w13_e.shape[0] <= 0:
            raise ValueError(
                f"{context}: layer {l_idx} EPLB w13 slots ({w13_e.shape[0]}) != "
                f"w2 slots ({w2_e.shape[0]}) or non-positive"
            )
        slots = int(w13_e.shape[0])
        row_slots = local_slot_tbl[l_idx - first_moe]
        max_slot = int(row_slots.max().item())
        if max_slot >= slots:
            raise ValueError(
                f"{context}: layer {l_idx} EPLB table references slot {max_slot} >= "
                f"shard slots {slots}"
            )
        assigned = sorted(int(v) for v in row_slots[row_slots >= 0].cpu().tolist())
        if assigned != list(range(slots)):
            raise ValueError(
                f"{context}: layer {l_idx} local_slot assignments {assigned} must cover "
                f"physical slots 0..{slots - 1} exactly once"
            )

    if plan is not None:
        if rank is None:
            raise ValueError(f"{context}: rank must be provided when validating against plan")
        exp_ls, exp_rc, exp_rr = build_rank_eplb_tables(plan, rank, expected_device)
        if not (
            torch.equal(local_slot_tbl, exp_ls)
            and torch.equal(replica_count_tbl, exp_rc)
            and torch.equal(replica_rank_tbl, exp_rr)
        ):
            raise ValueError(
                f"{context}: device EPLB tables for rank {rank} disagree with validated plan"
            )


def verify_fixed_eplb_plan_consistent(
    plan: HyV4FixedEPLBPlan,
    *,
    rank: int,
    device: torch.device,
    group=None,
) -> None:
    """Verify every rank loaded the identical fixed EPLB map before any P2P transfer.

    Exchanges each rank's 32-byte canonical SHA-256 digest via ``all_gather``
    so mismatched valid map files across nodes fail closed uniformly on all ranks
    instead of silently transferring weights for a different logical expert.
    (A single rank failing local JSON parse before reaching the collective raises
    locally during worker startup and relies on distributed supervisor teardown.)
    """
    if plan.world_size <= 1:
        return
    if not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError(
            "HY4 fixed EPLB cross-rank consistency check requires an initialized "
            f"torch.distributed process group for world_size={plan.world_size}"
        )
    local_bytes = list(plan.canonical_digest())
    local_t = torch.tensor(local_bytes, dtype=torch.uint8, device=device)
    gathered = [
        torch.empty_like(local_t) for _ in range(plan.world_size)
    ]
    dist.all_gather(gathered, local_t, group=group)
    ref = bytes(gathered[0].cpu().tolist())
    mismatched = [
        r for r, t in enumerate(gathered) if bytes(t.cpu().tolist()) != ref
    ]
    if mismatched:
        raise ValueError(
            f"HY4 fixed EPLB map mismatch across ranks before P2P replication "
            f"(rank={rank}, source={plan.source}, mismatched_ranks={mismatched}, "
            f"rank0_sha256={ref.hex()[:16]}). Ensure every node loads the exact same map file."
        )


def replicate_extra_expert_slots(
    w13_base: torch.Tensor,
    w2_base: torch.Tensor,
    plan: HyV4FixedEPLBPlan,
    moe_layer_idx: int,
    *,
    rank: int,
    group=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Populate ``[slots_per_rank, ...]`` expert tensors via one-time P2P exchange.

    Slots ``0..base-1`` hold this rank's canonical weights so prefill can slice
    ``w13[:base]`` / ``w2[:base]`` zero-copy. Slots ``base..slots_per_rank-1``
    are copied from each logical expert's canonical owner rank ``e // base``.
    """
    base = plan.base_experts_per_rank
    slots = plan.slots_per_rank
    if w13_base.shape[0] != base or w2_base.shape[0] != base:
        raise ValueError(
            f"Expected {base} canonical experts, got w13={tuple(w13_base.shape)} "
            f"w2={tuple(w2_base.shape)}"
        )
    if slots == base:
        return w13_base, w2_base

    device = w13_base.device
    w13_full = torch.empty((slots, *w13_base.shape[1:]), dtype=w13_base.dtype, device=device)
    w2_full = torch.empty((slots, *w2_base.shape[1:]), dtype=w2_base.dtype, device=device)
    w13_full[:base].copy_(w13_base)
    w2_full[:base].copy_(w2_base)

    rank_table = plan.layers[moe_layer_idx]
    ops: list[dist.P2POp] = []
    for dst_r in range(plan.world_size):
        for slot_idx in range(base, slots):
            logical_e = rank_table[dst_r][slot_idx]
            src_r = logical_e // base
            src_local = logical_e % base
            if src_r == dst_r:
                if rank == dst_r:
                    w13_full[slot_idx].copy_(w13_base[src_local])
                    w2_full[slot_idx].copy_(w2_base[src_local])
                continue
            if rank == src_r:
                ops.append(dist.P2POp(dist.isend, w13_base[src_local].contiguous(), dst_r, group=group))
                ops.append(dist.P2POp(dist.isend, w2_base[src_local].contiguous(), dst_r, group=group))
            elif rank == dst_r:
                ops.append(dist.P2POp(dist.irecv, w13_full[slot_idx], src_r, group=group))
                ops.append(dist.P2POp(dist.irecv, w2_full[slot_idx], src_r, group=group))

    if ops:
        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()
    return w13_full, w2_full


def simulate_plan_max_load(
    plan: HyV4FixedEPLBPlan,
    histograms: Sequence[Sequence[float]],
    *,
    tp_size: int = 8,
) -> dict:
    """Evaluate a fixed EPLB plan against held-out routing histograms."""
    base = plan.base_experts_per_rank
    canon_max_sum = 0.0
    plan_max_sum = 0.0
    canon_tp_sum = 0.0
    plan_tp_sum = 0.0
    mean_sum = 0.0
    for l_idx, raw_counts in enumerate(histograms):
        counts = [float(c) for c in raw_counts]
        layer_mean = sum(counts) / plan.world_size
        mean_sum += layer_mean
        canon_loads = [
            sum(counts[r * base:(r + 1) * base]) for r in range(plan.world_size)
        ]
        canon_max_sum += max(canon_loads)
        canon_tp_sum += sum(
            max(canon_loads[g:g + tp_size]) for g in range(0, plan.world_size, tp_size)
        ) / max(1, plan.world_size // tp_size)

        rank_table = plan.layers[l_idx]
        rep = [0] * plan.num_logical_experts
        for slots in rank_table:
            for e in slots:
                rep[e] += 1
        plan_loads = [
            sum(counts[e] / rep[e] for e in slots) for slots in rank_table
        ]
        plan_max_sum += max(plan_loads)
        plan_tp_sum += sum(
            max(plan_loads[g:g + tp_size]) for g in range(0, plan.world_size, tp_size)
        ) / max(1, plan.world_size // tp_size)

    return {
        "mean_load": mean_sum,
        "canonical_max_load": canon_max_sum,
        "eplb_max_load": plan_max_sum,
        "canonical_skew_ratio": canon_max_sum / max(mean_sum, 1e-9),
        "eplb_skew_ratio": plan_max_sum / max(mean_sum, 1e-9),
        "skew_reduction_frac": (
            (canon_max_sum - plan_max_sum) / max(canon_max_sum - mean_sum, 1e-9)
        ),
        "canonical_tp_max_load": canon_tp_sum,
        "eplb_tp_max_load": plan_tp_sum,
    }


__all__ = [
    "DEFAULT_BUNDLED_MAP_NAME",
    "HyV4FixedEPLBPlan",
    "SCHEMA_VERSION",
    "build_fixed_eplb_plan",
    "build_rank_eplb_tables",
    "bundled_eplb_map_path",
    "load_fixed_eplb_plan",
    "replicate_extra_expert_slots",
    "simulate_plan_max_load",
    "validate_fixed_eplb_plan",
    "validate_rank_eplb_tables",
    "verify_fixed_eplb_plan_consistent",
]
