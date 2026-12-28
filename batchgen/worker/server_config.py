"""Server config: the runtime configuration a worker cohort serves with.

Responsibility: Hold immutable cohort configuration snapshots and process-wide worker diagnostic flags.
Owns: Immutable ServerConfig snapshots and import-time diagnostic flag values.
Depends on: Python standard library only.
Out of scope: Runtime state mutation, scheduling decisions, or log emission.

Monitoring needs the server to say, from its own logs, what it is running:
the attention / MoE parallelism per phase (declared by the model's
parallel-strategy manager, see ``batchgen.contracts.parallel_declaration``), the
CUDA-graph configuration with the owning model's bucket ladder, the host- and
device-KV pool sizes, the GPU memory fraction and the derived scheduling
pool capacity. All of it is owned by worker-side objects, so — exactly like
the code identity — local rank 0 of every node snapshots it at the end of
its start-up, it travels with the deployment-capacity publication, and the
server logs it once per worker generation and node (``ServerConfig.log_line``)
before the generation serves its first request. A multi-node deployment
therefore prints one line per node, each under its own ``node=`` value.

Every value is reported as its owner holds it, never re-derived:

``prefill_attn`` / ``prefill_moe`` / ``decode_attn`` / ``decode_moe``
    The slots of the server's layout, rendered. Every model has one: a model
    without a layout is refused at start.
``cuda_graphs`` / ``graph_buckets``
    The owning model's decode-graph declaration and its installed or captured
    bucket ladder; ``none`` when no decode graph is declared.
``host_kv_gib`` / ``host_kv_pages``
    The node's configured host-KV budget and its shared region's total page
    count (per region; a dual-region DSA pool keeps equal page counts).
``device_kv_gib`` / ``device_kv_pages``
    The measured device-KV pool of this node's rank 0 device, and its paged
    manager's total page count (per region, as above).
``gpu_memory_frac``
    The launch argument the pool was measured under.
``max_pool``
    The scheduling capacity the trajectory pool derived: the same number the
    worker publishes as ``total_capacity``.
``prefill_wave_tokens``
    The compute-token budget one prefill attention group forms a wave against
    (clause C7): ``--prefill-wave-micro-batches`` times the server prefill
    mode's per-micro-batch token cap.
``num_layers`` / ``num_layers_full``
    The transformer layer count the engine serves, and the checkpoint's full
    count. They differ only under the internal ``--debug-num-layers``
    truncation (``batchgen.config.layer_truncation``), whose outputs are
    meaningless: a result extractor must refuse any run whose line has
    ``num_layers`` < ``num_layers_full``.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": 'Immutable worker cohort runtime configuration snapshot (layouts, buckets, KV pools, capacities).',
    "state_lifetime": 'process',
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

LOG_TAG = "[SERVER_CONFIG]"
BATCHGEN_CB_DEBUG = os.environ.get("BATCHGEN_CB_LOG", "").upper() == "DEBUG"
BATCHGEN_MULTI_BATCH_DIAG = os.environ.get("BATCHGEN_MULTI_BATCH_DIAG", "0") == "1"

try:
    from batchgen.contracts.parallel_declaration import (
        ParallelDeclarationError,
        parse_module_token,
    )
except ImportError:
    from batchgen.contracts.parallel_declaration import ParallelDeclarationError

    _SLOT_TOKEN = re.compile(
        r"none|dp:(?:resident|streamed|partial)|(?:tp|ep)\d+(?:\+cp)?:(?:resident|streamed|partial)"
    )

    def parse_module_token(value: Any) -> Any:
        if not isinstance(value, str) or not _SLOT_TOKEN.fullmatch(value):
            raise ParallelDeclarationError(f"invalid module token {value!r}")
        return value


LOG_TAG = "[SERVER_CONFIG]"

# The line's key order is the dataclass field order below; parsed by tooling,
# so every field is always present and no value contains a space.
_FIELDS = (
    "prefill_attn",
    "prefill_moe",
    "decode_attn",
    "decode_moe",
    "cuda_graphs",
    "graph_buckets",
    "host_kv_gib",
    "host_kv_pages",
    "device_kv_gib",
    "device_kv_pages",
    "gpu_memory_frac",
    "max_pool",
    "prefill_wave_tokens",
    "num_layers",
    "num_layers_full",
)


def island_layout_log_line(layout, total_host_kv_gib: float) -> str:
    """Render server-wide groups separately from the leader snapshots."""
    return (
        f"{LOG_TAG} world_size={layout.prefill.world_size} num_islands={layout.num_islands} "
        f"island_size={layout.island_size} "
        f"prefill_attn={layout.prefill.attention.render()} prefill_moe={layout.prefill.moe.render()} "
        f"decode_attn={layout.decode.attention.render()} decode_moe={layout.decode.moe.render()} "
        f"total_host_kv_gib={total_host_kv_gib:.3f} "
        f"per_island_host_kv_gib={total_host_kv_gib / layout.num_islands:.3f}"
    )


class ServerConfigError(ValueError):
    """A server-config publication outside this module's contract."""


def _check_slot(name: str, value: Any) -> None:
    # The token grammar is owned by the renderer (parse_module_token is its
    # inverse); a second copy here once refused the decode-context-parallel
    # form "tp8+cp:resident" that the renderer produces.
    try:
        parse_module_token(value)
    except ParallelDeclarationError as exc:
        raise ServerConfigError(
            f"server config {name} {value!r} is not a rendered "
            f"ModuleParallelism token: {exc}"
        ) from exc


def _check_count(name: str, value: Any) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ServerConfigError(
            f"server config {name} must be a non-negative int, got {value!r}"
        )


def _check_gib(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ServerConfigError(
            f"server config {name} must be a non-negative number, got {value!r}"
        )


@dataclass(frozen=True)
class ServerConfig:
    prefill_attn: str
    prefill_moe: str
    decode_attn: str
    decode_moe: str
    cuda_graphs: bool
    # The owning decode-graph ladder; None when no graph is declared.
    graph_buckets: Optional[Tuple[int, ...]]
    host_kv_gib: float
    host_kv_pages: int
    device_kv_gib: float
    device_kv_pages: int
    gpu_memory_frac: float
    max_pool: int
    # Clause C7: one prefill attention group's compute-token budget per wave
    # (N x the per-micro-batch token cap), the quantity that should end a wave.
    prefill_wave_tokens: int
    # The layer count the engine serves, and the checkpoint's full count.
    # Unequal only under --debug-num-layers (outputs meaningless); a result
    # extractor must refuse a line with num_layers < num_layers_full.
    num_layers: int
    num_layers_full: int

    def __post_init__(self) -> None:
        for name in ("prefill_attn", "prefill_moe", "decode_attn", "decode_moe"):
            _check_slot(name, getattr(self, name))
        if not isinstance(self.cuda_graphs, bool):
            raise ServerConfigError(
                f"server config cuda_graphs must be a bool, got {self.cuda_graphs!r}"
            )
        if self.graph_buckets is not None:
            buckets = self.graph_buckets
            if (
                not isinstance(buckets, tuple)
                or not buckets
                or any(
                    not isinstance(b, int) or isinstance(b, bool) or b <= 0
                    for b in buckets
                )
                or list(buckets) != sorted(set(buckets))
            ):
                raise ServerConfigError(
                    "server config graph_buckets must be a strictly increasing "
                    f"non-empty tuple of positive ints, got {buckets!r}"
                )
            if not self.cuda_graphs:
                raise ServerConfigError(
                    "server config cannot carry captured graph_buckets with "
                    "cuda_graphs off"
                )
        for name in ("host_kv_pages", "device_kv_pages", "max_pool"):
            _check_count(name, getattr(self, name))
        tokens = self.prefill_wave_tokens
        if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 1:
            raise ServerConfigError(
                f"server config prefill_wave_tokens must be a positive int, got {tokens!r}"
            )
        for name in ("num_layers", "num_layers_full"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ServerConfigError(
                    f"server config {name} must be a positive int, got {value!r}"
                )
        if self.num_layers > self.num_layers_full:
            raise ServerConfigError(
                f"server config num_layers={self.num_layers} cannot exceed "
                f"num_layers_full={self.num_layers_full}: layer truncation "
                "only serves a prefix"
            )
        for name in ("host_kv_gib", "device_kv_gib"):
            _check_gib(name, getattr(self, name))
        frac = self.gpu_memory_frac
        if isinstance(frac, bool) or not isinstance(frac, (int, float)) or not 0 < frac <= 1:
            raise ServerConfigError(
                f"server config gpu_memory_frac must be in (0, 1], got {frac!r}"
            )

    def as_dict(self) -> Dict[str, Any]:
        payload = {name: getattr(self, name) for name in _FIELDS}
        if self.graph_buckets is not None:
            payload["graph_buckets"] = list(self.graph_buckets)
        return payload

    @classmethod
    def from_dict(cls, payload: Any) -> "ServerConfig":
        if not isinstance(payload, dict) or set(payload) != set(_FIELDS):
            raise ServerConfigError(
                f"server config must be an object with exactly {list(_FIELDS)}, "
                f"got {payload!r:.300}"
            )
        values = dict(payload)
        buckets = values["graph_buckets"]
        if buckets is not None:
            if not isinstance(buckets, (list, tuple)):
                raise ServerConfigError(
                    f"server config graph_buckets must be a list, got {buckets!r}"
                )
            values["graph_buckets"] = tuple(buckets)
        return cls(**values)

    def log_line(self, generation: int, node: int, island_id: Optional[int] = None) -> str:
        """The one server-log line of this config; parsed by tooling, so
        every field is always present and no value contains a space."""
        island = "" if island_id is None else f"island_id={int(island_id)} "
        buckets = (
            "none"
            if self.graph_buckets is None
            else ",".join(str(b) for b in self.graph_buckets)
        )
        return (
            f"{LOG_TAG} generation={int(generation)} node={int(node)} {island}"
            f"prefill_attn={self.prefill_attn} prefill_moe={self.prefill_moe} "
            f"decode_attn={self.decode_attn} decode_moe={self.decode_moe} "
            f"cuda_graphs={'on' if self.cuda_graphs else 'off'} "
            f"graph_buckets={buckets} "
            f"host_kv_gib={self.host_kv_gib:.3f} host_kv_pages={self.host_kv_pages} "
            f"device_kv_gib={self.device_kv_gib:.3f} "
            f"device_kv_pages={self.device_kv_pages} "
            f"gpu_memory_frac={self.gpu_memory_frac:g} max_pool={self.max_pool} "
            f"prefill_wave_tokens={self.prefill_wave_tokens} "
            f"num_layers={self.num_layers} num_layers_full={self.num_layers_full}"
        )
