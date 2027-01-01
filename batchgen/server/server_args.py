"""Server argument parsing and validation utilities."""

MODULE_CONTRACT = {
    "purpose": 'Server CLI argument schema, parsing, and model-agnostic validation via narrow launch capabilities.',
    "state_lifetime": 'process',
    "owned_mutable_state": (),
    "allowed_collaborators": (
        'batchgen.worker.engine.composition_root',
        'batchgen.contracts.deprecation',
        'batchgen.prefix_reuse.config',
        'batchgen.server.runtime_identity',
    ),
}

import argparse
import math
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from batchgen.worker.engine.composition_root import (
    ensure_kv_catalog_initialized,
    get_model_launch_capabilities,
    list_spec_algorithms,
    require_cuda_graph_flag_supported,
    resolve_serving_spec_settings,
    validate_decode_options,
    verify_published_distributed_weight_store,
)
from batchgen.contracts.server_launch import (
    DistributedWeightStorePreflightRequest,
)
from batchgen.contracts.deprecation import reject_legacy_decode_options
from batchgen.eventlog.process import (
    DEFAULT_LOG_LEVEL,
    add_logging_args,
    resolve_log_dir,
)
from batchgen.server.runtime_identity import RuntimeIdentity


def _require_finite_number(value, name, *, allow_zero=False):
    valid = (isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value))
    if not valid or (value < 0 if allow_zero else value <= 0):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {bound} number")


def _validate_timeout_numbers(args):
    for name in ("watchdog_timeout", "watchdog_test_stuck_time",
                 "watchdog_heartbeat_interval", "decode_step_timeout",
                 "startup_timeout", "startup_phase_timeout_scale"):
        value = getattr(args, name)
        if value is not None:
            _require_finite_number(value, name, allow_zero=name in (
                "watchdog_timeout", "watchdog_test_stuck_time"))


def is_port_available(port: int) -> bool:
    """Return whether a port is available."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("", port))
            sock.listen(1)
            return True
        except (socket.error, OverflowError):
            return False


def parse_host_port(addr: str) -> tuple[str, int]:
    """Parse a host:port string."""
    if ":" not in addr:
        raise ValueError(f"Address must be in host:port format, got '{addr}'")
    host, port_str = addr.rsplit(":", 1)
    host = host or "0.0.0.0"
    try:
        port = int(port_str)
    except ValueError as exc:
        raise ValueError(f"Invalid port in address '{addr}'") from exc
    return host, port


def _validate_port_range(name: str, port: int) -> None:
    if port <= 0 or port > 65535:
        raise ValueError(f"Invalid {name}: {port}")


def _ensure_local_port_free(port: int, label: str) -> None:
    if not is_port_available(port):
        raise ValueError(f"{label} port {port} is not available on this node")


def _default_storage_path() -> Path:
    """Return default storage path under batchgen directory."""
    return Path(__file__).parent.parent / "storage"


class WeightSourceError(ValueError):
    """The launch names no usable host-weight source for its model/topology."""


def _prefill_moe_mode(value: str) -> str:
    """--prefill-moe-mode: streamed or resident_ep. The retired value that
    named an expert group inside the mode is refused with its replacement."""
    mode = value.strip().lower()
    if mode == "streamed_sp8":
        raise argparse.ArgumentTypeError(
            "streamed_sp8 is retired: the expert group is its own parameter; "
            "pass --prefill-moe-mode streamed --prefill-moe-ep 8"
        )
    if mode not in ("streamed", "resident_ep"):
        raise argparse.ArgumentTypeError(
            f"invalid choice: {value!r} (choose from 'streamed', 'resident_ep')"
        )
    return mode


def _launch_converted_ckpt_dir(args: "ServerArgs") -> Optional[Path]:
    """The converted checkpoint this launch names, as the worker resolves it.

    ``WorkerManager`` uses ``--converted-ckpt-dir``, else
    ``<--cache-dir>/converted_ckpt``. Without either it falls back to the
    working directory, which identifies nothing, so that case is ``None``.
    """
    if args.converted_ckpt_dir is not None:
        return Path(args.converted_ckpt_dir)
    if args.cache_dir is not None:
        return Path(args.cache_dir) / "converted_ckpt"
    return None


def _validate_distributed_weight_source(args: "ServerArgs") -> None:
    """Preflight of a ``--distributed-weight-config`` launch.

    Refuses before any server resource exists unless the config is the
    completed output of the store builder for exactly this node, built from
    the converted checkpoint this launch names, and a sample of the store
    still hashes to its completion manifest. Each refusal ends with the exact
    builder command that rebuilds the store.
    """
    if not args.distributed_weight_config.is_file():
        raise WeightSourceError(
            "distributed_weight_config does not exist: "
            f"{args.distributed_weight_config}"
        )
    caps = get_model_launch_capabilities(args.model)
    if not caps.supports_distributed_weight_store:
        raise WeightSourceError(caps.distributed_store_unsupported_message)
    if (
        args.nnodes not in caps.distributed_weight_node_counts
        or args.world_size != args.nnodes * caps.distributed_weight_gpus_per_node
    ):
        raise WeightSourceError(caps.distributed_store_topology_message)

    verify_published_distributed_weight_store(
        DistributedWeightStorePreflightRequest(
            model_name=args.model,
            config_path=args.distributed_weight_config,
            converted_ckpt=_launch_converted_ckpt_dir(args),
            cache_dir=args.cache_dir,
            node_rank=args.node_rank,
            num_nodes=args.nnodes,
        )
    )


#: Launch-to-ready bound every server gets unless the launch names another
#:.
DEFAULT_STARTUP_TIMEOUT_S = 3600.0
#: Clause C7: one prefill attention
#: group's wave compute-token budget is N x the per-micro-batch token
#: cap, N in [2, 8], default 4 (approved default; calibration pending).
DEFAULT_PREFILL_WAVE_MICRO_BATCHES = 4
PREFILL_WAVE_MICRO_BATCHES_RANGE = (2, 8)


@dataclass
class ServerArgs:
    """Server configuration."""

    model: str
    instance_id: str = "default"
    runtime_mode: str = "exclusive"
    lane_lease_manifest_fd: Optional[int] = None
    listen_ip: str = "0.0.0.0"
    listen_port: int = 10900
    hf_cache_dir: Optional[Path] = None
    cache_dir: Optional[Path] = None
    converted_ckpt_dir: Optional[Path] = None
    distributed_weight_config: Optional[Path] = None
    # Explicit opt-in to the replicated parameter server on Kimi-K3 multi-node,
    # where the distributed host-weight store is the default path.
    replicated_weights: bool = False
    # One read-only parameter-server copy per NUMA node, each first-touched on
    # that node's CPUs, for multi-DP-island serving. Declared ahead of its
    # implementation so the flag surface is frozen; a launch that sets it is
    # refused until the island runtime lands.
    numa_replicated_weights: bool = False
    # Enable the DeepEP low-latency EP exchange for the decode graph (generic across
    # EP models). Default off = NCCL all_gather + reduce_scatter; on requires the
    # DeepEP build and fails fast at startup if it is unavailable (no silent NCCL fallback).
    enable_deepep: bool = False
    # Server-level prefill MoE mode for models that declare prefill MoE
    # modes. None = the model's default, which is streaming; every prefill
    # wave of the server runs the one mode chosen here.
    prefill_moe_mode: Optional[str] = None
    # Decode-only opt-in fixed expert placement/replication
    # (--decode-eplb-mode / --decode-eplb-map); "off" = the model's default
    # decode placement.
    decode_eplb_mode: str = "off"
    decode_eplb_map: Optional[Path] = None
    # The group sizes of the server's parallel layout, one per phase and
    # module: the ranks one attention shard group (TP) or one expert
    # partition (EP) spans. None = the model's default for the machine. A
    # value the model does not resolve to is refused at start-up by name.
    prefill_attention_tp: Optional[int] = None
    prefill_moe_ep: Optional[int] = None
    prefill_moe_tp: Optional[int] = None
    # Clause C7: per-micro-batch token caps one prefill attention group takes
    # per wave; its compute-token budget is this times the cap. Range [2, 8].
    prefill_wave_micro_batches: int = DEFAULT_PREFILL_WAVE_MICRO_BATCHES
    decode_attention_tp: Optional[int] = None
    decode_moe_ep: Optional[int] = None
    decode_moe_tp: Optional[int] = None
    # Decode context parallel: the decode attention group stores each KV token
    # on one of its ranks (kv_shard "context_parallel"); refused by name by a
    # model that does not implement it.
    decode_attention_cp: bool = False
    # Decode TP-sum transport (vLLM CustomAllreduce). None = planner default:
    # ON for eligible linear-attention models on a single node at world size 8,
    # OFF elsewhere.
    # --decode-custom-allreduce / --no-decode-custom-allreduce force a value;
    # validate_server_args resolves None to a concrete bool.
    decode_custom_allreduce: Optional[bool] = None
    # Decode collective backend: None = derived from decode_custom_allreduce
    # ("custom_ar" if True else "nccl"); explicit choice among
    # {"nccl", "custom_ar", "mixed_comm"}.
    decode_comm_backend: Optional[str] = None
    # How a pool-served prefill wave assigns its sequences to ranks, and
    # whether the packer scores its targets by predicted seconds. Both shape
    # the workload of the whole server, so they are launch parameters and a
    # run under either value is an ordinary (official) run.
    prefix_rank_assignment_mode: str = "packing_v2"
    prefix_rank_cost_profile: str = "on"
    # Decode-MoE implementation selection between versioned
    # alternatives: grouped-marlin resident (default) or the fused
    # flashinfer trtllm-gen SiTU path (explicit opt-in).
    k3_moe_decode_impl: str | None = None
    # Attention-TP8: explicit per-node user KDA sequence slots,
    # overriding the planner's derivation (None = derive). The planner
    # validates it against the decode HBM account and fails at launch when it
    # does not fit; the bucket table and the [REFILL-PLAN] launch marker key
    # off the effective value.
    num_kda_slots: Optional[int] = None
    expert_weight_layout: str = "auto"
    # Attention-TP8: planned prompt + decode tokens per row, the
    # context the KDA sequence slots are solved at (a launch decision: the
    # pool and bucket table are sized once per lifetime). None uses the
    # profile's declared context.
    planned_row_context: Optional[int] = None
    enable_hugetlbfs: bool = False
    fast_init: bool = False
    dist_init_addr: str = "localhost:12355"
    # host:port of the server-level restart control store node 0 hosts. Only
    # meaningful with --nnodes > 1; derived from dist_init_addr when unset.
    restart_control_addr: Optional[str] = None
    # Whether one node's fatal error, or its loss, makes every node exit
    # nonzero instead of leaving the survivors in workers_down. None until
    # validate_server_args resolves it: on for nnodes > 1, off on one node.
    cluster_fail_fast: Optional[bool] = None
    pynccl_port_base: int = 20003
    pynccl_port_span: int = 100
    kv_dtype: str = "bfloat16"
    host_kv_cache_size: Optional[int] = None
    # DIAGNOSTIC (glm52 memcpy32_post A/B): capture GLM-5 whole-model decode
    # graphs without per-layer host-KV staging; decode tokens are then never
    # appended to host KV. Launch-scoped because graphs are captured once per
    # server lifetime, so a debug-state key cannot express it.
    glm5_disable_decode_host_kv_staging: bool = False
    # INTERNAL (model bring-up): serve only the first N transformer layers.
    # Startup loads a fraction of the weights and outputs are meaningless;
    # the run is marked in [SERVER_CONFIG] (num_layers < num_layers_full) so the
    # benchmark ledger refuses it as an official result.
    # Launch-scoped because every layer-count consumer (weight maps, KV pools,
    # planners, graphs) is sized at startup. None = all layers (production).
    debug_num_layers: Optional[int] = None
    enable_prefix_cache: bool = False
    prefix_cache_debug_stats: bool = False
    # Shared-prefix-aware capacity accounting is the default: a prefix several
    # sequences read from one physical copy is charged once per resource, so
    # reuse raises admitted concurrency instead of only saving compute. The
    # opt-out restores the per-row logical charge for comparison runs.
    shared_prefix_admission: bool = True
    gpu_arch: Optional[str] = None
    nnodes: int = 1
    node_rank: int = 0
    world_size: int = 1
    storage_path: Optional[Path] = None  # Default set in __post_init__
    save_result: bool = False  # Save direct inference results to outputs/
    watchdog_timeout: Optional[float] = None  # Disabled by default
    watchdog_test_stuck_time: float = 0.0
    watchdog_heartbeat_interval: Optional[float] = None
    # Prepack optimization (default: enabled, recommended always on)
    enable_prepack: bool = True
    # Host KV watermark percentage (default: 70% free = underutilized threshold)
    host_kv_watermark: int = 70
    # Decode preemption: interrupt decode for prefill when host KV is underutilized (default: enabled)
    enable_decode_preemption: bool = True
    # GPU memory fraction for KV cache: gpu_kv_size = GPU_mem * frac - model_size (default: 0.9)
    gpu_memory_frac: float = 0.9
    max_model_len: Optional[int] = None
    speculative_algorithm: Optional[str] = None
    speculative_draft_model: Optional[str] = None
    speculative_num_tokens: Optional[int] = None
    speculative_kda_checkpoint_budget_bytes: int = 0
    decode_page_crossing_reserve: int = 0
    # Retained only to reject removed public options by name.
    decode_schedule: Optional[str] = None
    initial_gpu_page_buffer: Optional[int] = None
    extension_gpu_page_buffer: Optional[int] = None
    decision_frequency_pages: Optional[int] = None
    # EP with offloading settings
    enable_ep_with_offloading: bool = False  # Enable EP with partial expert offloading
    ep_offloading_ratio: float = 0.0  # Ratio of experts to offload (0.0-1.0)
    pre_dequantize_weights: bool = False  # Pre-dequantize MoE routed expert MXFP4 weights to BF16
    # Output parsing of chat responses. None = the model's declared default
    # (BaseTokenizer.parse_thinking_default / parse_tool_call_default);
    # True / False = forced on / off for every model.
    parse_thinking: Optional[bool] = None  # Extract reasoning_content from model output
    parse_tool_call: Optional[bool] = None  # Extract tool_calls from model output
    enable_cuda_graph: bool = False  # Explicitly enable CUDA graph capture for supported models
    disable_cuda_graphs: bool = False  # Explicit opt-out, matching the CLI
    cuda_graph_max_bucket_size: int = 128  # Max batch size per rank for CUDA graph capture
    cuda_graph_num_buckets: int = 16  # Number of CUDA graph bucket sizes
    persistent_phase_instances: bool = False  # Keep prefill/decode model instances across phase switches
    detokenization_include_special_tokens: bool = False  # When True, include special tokens in detokenized output
    # Dynamic host KV reservation settings
    host_kv_chunk_size: int = 8192  # Initial host KV chunk size in tokens (default: 8K)
    host_kv_eviction_watermark: int = 10  # Deprecated, ignored: host-KV eviction is growth-driven only
    enable_host_kv_eviction: bool = False  # Deprecated: eviction is always enabled when chunked host KV is active
    adaptive_chunk: bool = True  # EMA-based adaptive chunk sizing
    adaptive_chunk_min: int = 1024  # Minimum adaptive chunk size in tokens
    adaptive_chunk_max: int = 65536  # Maximum adaptive chunk size in tokens
    adaptive_chunk_ema_alpha: float = 0.1  # EMA smoothing factor
    adaptive_chunk_multiplier: float = 1.5  # Headroom multiplier on EMA
    # Batch output items, appended per request as it finishes (crash-resilient);
    # the only record of a batch's results. None = {storage_path}/incremental/.
    incremental_output_dir: Optional[str] = None
    # Decode step watchdog
    decode_step_timeout: Optional[float] = None  # Max seconds per decode step (None = disabled)
    # Startup timeout
    # Max seconds from launch to server ready; past it the server exits with
    # code 1 instead of hanging. 3600 s by default: a slow start is reported by the startup phase
    # watchdog per phase, a stuck one ends here.
    startup_timeout: Optional[float] = DEFAULT_STARTUP_TIMEOUT_S
    # Multiplies every per-phase startup budget the startup phase watchdog
    # enforces (batchgen.worker.startup_phases). One knob rather than one per
    # phase: the budgets are already generous and only their SCALE is
    # deployment-dependent (a slower filesystem, a larger store).
    startup_phase_timeout_scale: float = 1.0
    # Request pool: max QueryBook capacity. Must be > 0 (see validate_server_args).
    max_pool_size: int = 10240
    # Fixed node-shared host token pool budget. Sequence capacity is derived
    # from this budget and the model maximum context; max_pool_size is kept
    # only as a deprecated CLI compatibility field.
    input_ids_pool_size_gb: float = 50.0
    # IntakePool capacity: max total requests that can be queued.
    # Prevents OOM under high-load. Default 1M. Set 0 for unlimited.
    max_intake_capacity: int = 1_000_000
    # Structured event log root (absolute once parsed) and minimum level;
    # every process of this server, workers included, writes under it.
    log_dir: Optional[str] = None
    log_level: str = DEFAULT_LOG_LEVEL
    runtime_identity: RuntimeIdentity = field(init=False)

    def __post_init__(self):
        _validate_timeout_numbers(self)
        reject_legacy_decode_options(self)
        self.runtime_identity = RuntimeIdentity.create(
            self.instance_id,
            mode=self.runtime_mode,
        )
        if self.restart_control_addr is None:
            # The control store rides beside the rendezvous: node 0's host,
            # the next port. A malformed dist_init_addr is left for
            # validate_server_args to report, rather than failing here with a
            # complaint about a derived address the operator never typed.
            try:
                host, port = parse_host_port(self.dist_init_addr)
            except ValueError:
                pass
            else:
                self.restart_control_addr = f"{host}:{port + 1}"
        if self.storage_path is None:
            self.storage_path = _default_storage_path()
        # Default incremental output dir: {storage_path}/incremental/
        if self.incremental_output_dir is None:
            self.incremental_output_dir = str(self.storage_path / "incremental")

    def resolve_paths(self) -> None:
        """Normalize any path-like args."""
        if isinstance(self.hf_cache_dir, str):
            self.hf_cache_dir = Path(self.hf_cache_dir)
        if isinstance(self.cache_dir, str):
            self.cache_dir = Path(self.cache_dir)
        if isinstance(self.converted_ckpt_dir, str):
            self.converted_ckpt_dir = Path(self.converted_ckpt_dir)
        if isinstance(self.distributed_weight_config, str):
            self.distributed_weight_config = Path(
                self.distributed_weight_config
            )
        if isinstance(self.storage_path, str):
            self.storage_path = Path(self.storage_path)
        if self.decode_eplb_map is not None:
            # Resolved to an absolute path so the map survives worker
            # startup/chdir.
            self.decode_eplb_map = Path(self.decode_eplb_map).resolve()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BatchGen FastAPI server")
    parser.add_argument(
        "--model", type=str, required=True, help="HuggingFace model name"
    )
    parser.add_argument(
        "--instance-id",
        type=str,
        default="default",
        help=(
            "Logical server instance identifier used to namespace mutable "
            "runtime resources. Shared-host mode is not enabled by this flag."
        ),
    )
    parser.add_argument(
        "--runtime-mode",
        choices=("exclusive", "shared"),
        default="exclusive",
        help="Host admission mode (shared requires a launcher lease bundle)",
    )
    parser.add_argument(
        "--lane-lease-manifest-fd",
        type=int,
        default=None,
        help="Inherited descriptor for the shared-lane lease manifest",
    )
    parser.add_argument(
        "--listen-ip", type=str, default="0.0.0.0", help="Server listen IP"
    )
    parser.add_argument(
        "--listen-port", type=int, default=10900, help="Server listen port"
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Path to pre-downloaded model weights",
    )
    parser.add_argument(
        "--converted-ckpt-dir",
        type=Path,
        default=None,
        help="Path to pre-converted checkpoint directory (skips conversion step)",
    )
    parser.add_argument(
        "--num-kda-slots", type=int, help="User KDA state slots per node at attention TP8."
    )
    parser.add_argument(
        "--planned-row-context", type=int,
        help="Prompt plus decode tokens per row when sizing the KDA and KV pools.",
    )
    parser.add_argument(
        "--enable-deepep",
        action="store_true",
        help=(
            "Enable the DeepEP low-latency EP exchange for the decode graph "
            "(default: off = NCCL all_gather + reduce_scatter). Requires the DeepEP "
            "build; fails fast at startup if it is unavailable (no silent NCCL "
            "fallback). Generic across EP models; on supported multi-GPU TP8 "
            "layouts it also requires the matching DeepEP build."
        ),
    )
    parser.add_argument(
        "--prefix-rank-assignment-mode",
        choices=("packing_v2", "global_idx"),
        default="packing_v2",
        help=(
            "Rank assignment of a pool-served prefill wave, for every wave of "
            "this server. packing_v2 (default): the predicted-time packer, "
            "which gives a prefix family one group's pool and balances the "
            "groups. global_idx: arrival order."
        ),
    )
    parser.add_argument(
        "--prefix-rank-cost-profile",
        choices=("on", "off"),
        default="on",
        help=(
            "Whether the prefill wave packer scores its targets by predicted "
            "prefill seconds (on, default) or balances computed tokens (off), "
            "for every wave of this server."
        ),
    )
    parser.add_argument(
        "--prefill-attention-tp",
        type=int,
        default=None,
        help=(
            "Ranks one prefill attention shard group (tensor parallel) spans. Default: the model's layout for "
            "this machine. The server refuses, by name, a value the model "
            "does not resolve to."
        ),
    )
    parser.add_argument(
        "--prefill-wave-micro-batches",
        type=int,
        default=DEFAULT_PREFILL_WAVE_MICRO_BATCHES,
        help=(
            "Per-micro-batch token caps one prefill attention group takes per wave: "
            "a wave is formed against a compute-token budget of N x the cap "
            "(computed tokens: cached prefixes count zero, a prefix shared in "
            f"the wave counts once). Default {DEFAULT_PREFILL_WAVE_MICRO_BATCHES}, "
            f"range [{PREFILL_WAVE_MICRO_BATCHES_RANGE[0]}, "
            f"{PREFILL_WAVE_MICRO_BATCHES_RANGE[1]}]."
        ),
    )
    parser.add_argument(
        "--prefill-moe-ep",
        type=int,
        default=None,
        help=(
            "Ranks one prefill expert partition (expert parallel) spans. Default: the model's layout for "
            "this machine. The server refuses, by name, a value the model "
            "does not resolve to."
        ),
    )
    parser.add_argument(
        "--prefill-moe-tp",
        type=int,
        default=None,
        help=(
            "Ranks one prefill MoE tensor-parallel group spans: every rank "
            "streams every routed expert at a 1/group slice of the expert "
            "intermediate dimension. Mutually exclusive with --prefill-moe-ep. "
            "Default: the model's layout for this machine. The server refuses, "
            "by name, a value the model does not resolve to."
        ),
    )
    parser.add_argument(
        "--decode-attention-tp",
        type=int,
        default=None,
        help=(
            "Ranks one decode attention shard group (tensor parallel) spans. Default: the model's layout for "
            "this machine. The server refuses, by name, a value the model "
            "does not resolve to."
        ),
    )
    parser.add_argument(
        "--decode-moe-ep",
        type=int,
        default=None,
        help=(
            "Ranks one decode expert partition (expert parallel) spans. Default: the model's layout for "
            "this machine. The server refuses, by name, a value the model "
            "does not resolve to."
        ),
    )
    parser.add_argument(
        "--decode-attention-cp",
        action="store_true",
        help=(
            "Decode context parallel: the decode attention group keeps every "
            "sequence on all its ranks but stores each KV token on exactly one "
            "of them, and the ranks merge their partial attention by "
            "log-sum-exp. Needs a tensor-parallel decode attention group. The "
            "server refuses it by name for a model that does not implement it."
        ),
    )
    parser.add_argument(
        "--decode-custom-allreduce",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Use vLLM CustomAllreduce for eligible linear-attention decode TP "
            "sums on a single node with TP8. Larger payloads use NCCL. "
            "Default (no flag): ON exactly for that layout, OFF elsewhere; "
            "--no-decode-custom-allreduce forces the NCCL transport."
        ),
    )
    parser.add_argument(
        "--decode-comm-backend",
        choices=("nccl", "custom_ar", "mixed_comm"),
        default=None,
        help=(
            "Explicit decode collective transport for single-node TP8: "
            "nccl, custom_ar (vLLM CustomAllreduce), or mixed_comm "
            "(FlashInfer mixed_comm VMM/multicast for bf16 AR + fp32 combine "
            "AR + packed fp32 MoE dispatch AG). Default: derived from "
            "--decode-custom-allreduce."
        ),
    )
    parser.add_argument(
        "--decode-moe-tp",
        type=int,
        default=None,
        help=(
            "Ranks one decode MoE tensor-parallel group spans: every rank "
            "holds every routed expert at a 1/group slice of the expert "
            "intermediate dimension; tokens are gathered and combined exactly as "
            "in --decode-moe-ep, only the shard differs. "
            "Mutually exclusive with --decode-moe-ep. Default: the model's "
            "layout for this machine. The server refuses, by name, a value "
            "the model does not resolve to."
        ),
    )
    parser.add_argument(
        "--prefill-moe-mode",
        type=_prefill_moe_mode,
        default=None,
        help=(
            "Prefill MoE mode for every prefill wave of this server, on models "
            "that declare prefill MoE modes; no batch can change it: streamed "
            "(default) or resident_ep. streamed: the routed experts are "
            "streamed from host; --prefill-moe-ep gives the ranks one expert "
            "partition spans (1: every rank streams all experts, only with "
            "unsharded latent MoE projections and node-local weights; 8: each "
            "of a node's eight TP ranks streams its share), default by weight "
            "topology. resident_ep keeps every rank's EP shard resident from "
            "startup and runs every wave, the first included, against it. "
            "The model refuses a mode its topology cannot run at startup, and "
            "a model without prefill MoE modes refuses the option."
        ),
    )
    parser.add_argument(
        "--decode-eplb-mode",
        choices=("off", "fixed"),
        default="off",
        help=(
            "Opt-in fixed decode expert placement/replication. off (default): "
            "the model's default decode expert placement. fixed: decode runs "
            "under a fixed expert placement/replication; a model that does "
            "not support fixed decode expert placement refuses the option at "
            "startup by name."
        ),
    )
    parser.add_argument(
        "--decode-eplb-map",
        type=Path,
        default=None,
        help=(
            "Optional JSON placement file for --decode-eplb-mode fixed; the "
            "map file must exist on each node."
        ),
    )
    parser.add_argument(
        "--distributed-weight-config",
        type=Path,
        default=None,
        help=(
            "Node-local distributed host-weight source configuration. "
            "When set, the server skips the replicated parameter server and "
            "workers map the compact store described by this file."
        ),
    )
    parser.add_argument(
        "--replicated-weights",
        action="store_true",
        default=False,
        help=(
            "Explicit opt-in to the replicated parameter server for Kimi-K3 "
            "multi-node serving (the distributed host-weight store is the "
            "default there; see docs/deploy-kimi-k3-h200.md §6)."
        ),
    )
    parser.add_argument(
        "--numa-replicated-weights",
        action="store_true",
        default=False,
        help=(
            "Reserved: one read-only parameter-server copy per NUMA node, "
            "first-touched on that node, for multi-DP-island serving. Not "
            "implemented yet; a launch that sets it is refused."
        ),
    )
    parser.add_argument(
        "--enable-hugetlbfs",
        action="store_true",
        help="Enable hugeTLBFS for shared memory (requires system support)",
    )
    parser.add_argument(
        "--fast-init",
        action="store_true",
        help="Back the shared weights and host KV cache with transparent huge "
             "pages (THP) for faster memory registration. The regions are "
             "unnamed memfds in every mode; this flag only adds THP. "
             "Requires: (1) echo always > /sys/kernel/mm/transparent_hugepage/shmem_enabled, "
             "(2) root access (for pre-allocation memory compaction). "
             "Automatically runs drop_caches + compact_memory before allocation "
             "to defragment physical memory for stable 2MB THP pages.",
    )
    parser.add_argument(
        "--dist-init-addr",
        type=str,
        default="localhost:12355",
        help="torch.distributed init addr",
    )
    parser.add_argument(
        "--restart-control-addr",
        type=str,
        default=None,
        help="Address (host:port) of the restart control store node 0 hosts "
             "for coordinated worker-pool restarts; only used with "
             "--nnodes > 1. Default: --dist-init-addr host, port + 1",
    )
    parser.add_argument(
        "--cluster-fail-fast",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="With --nnodes > 1, a fatal worker error on any node, a node "
             "whose heartbeat stops, or the loss of node 0 makes every node "
             "tear down and exit nonzero. --no-cluster-fail-fast keeps the "
             "survivors up in workers_down instead. Default: on when "
             "--nnodes > 1; a single-node launch rejects the flag",
    )
    parser.add_argument(
        "--pynccl-port-base",
        type=int,
        default=20003,
        help="First port in this runtime's bounded PyNccl range",
    )
    parser.add_argument(
        "--pynccl-port-span",
        type=int,
        default=100,
        help="Number of ports reserved for PyNccl initialization and recovery",
    )
    parser.add_argument(
        "--kv-dtype", type=str, default="bfloat16",
        help="KV cache dtype (default bfloat16, Hy4-Flash also supports fp8_ds_mla)",
    )
    parser.add_argument(
        "--host-kv-cache-size",
        type=int,
        default=None,
        help="Host KV cache size (GB)",
    )
    parser.add_argument(
        "--expert-weight-layout",
        type=str,
        choices=["auto", "native", "marlin"],
        default="auto",
        help="Stored weight layout for the quantized (MXFP4) experts: auto "
        "(default) derives from the experts' serving kernel backends — "
        "marlin only where a marlin kernel backend consumes it (Hopper), "
        "checkpoint-native packing on Blackwell; native/marlin override "
        "explicitly",
    )
    parser.add_argument(
        "--k3-moe-decode-impl",
        type=str,
        choices=["marlin", "flashinfer_trtllm", "bg_sm100"],
        default=None,
        help="Resident decode MoE implementation: grouped marlin, FlashInfer "
        "trtllm-gen or BatchGen SM100/SM103. Unset resolves by machine "
        "family: native trtllm-gen on Blackwell, marlin on Hopper",
    )
    parser.add_argument(
        "--enable-prefix-cache",
        action="store_true",
        default=False,
        help="Enable page-level Host prefix-cache reuse for qualified models",
    )
    parser.add_argument(
        "--prefix-cache-debug-stats",
        action="store_true",
        default=False,
        help="Log prefix-cache lifecycle statistics",
    )
    parser.add_argument(
        "--no-shared-prefix-admission",
        dest="shared_prefix_admission",
        action="store_false",
        default=True,
        help=(
            "Charge every sequence its whole prefix in admission accounting "
            "even when sequences share one physical copy. Default is to "
            "charge a shared prefix once per resource"
        ),
    )
    parser.add_argument(
        "--gpu-arch", type=str, default=None, help="GPU architecture hint"
    )
    parser.add_argument(
        "--nnodes", type=int, default=1, help="Total nodes in the cluster"
    )
    parser.add_argument(
        "--node-rank", type=int, default=0, help="Rank of this node"
    )
    parser.add_argument(
        "--world-size", type=int, default=1, help="Total world size"
    )
    parser.add_argument(
        "--storage-path",
        type=Path,
        default=None,
        help="Directory for uploaded files, batches, and outputs. Default: batchgen/storage/",
    )
    parser.add_argument(
        "--save-result",
        action="store_true",
        help="Save direct inference results to {storage_path}/outputs/ as JSONL files",
    )
    parser.add_argument(
        "--watchdog-timeout",
        type=float,
        default=None,
        help="Watchdog timeout in seconds per micro-batch/decode step. Default: disabled. Recommended: 300 for production.",
    )
    parser.add_argument(
        "--no-watchdog",
        action="store_true",
        help="Disable worker watchdog (default behavior, kept for compatibility)",
    )
    parser.add_argument(
        "--watchdog-test-stuck-time",
        type=float,
        default=0.0,
        help="Deliberately sleep during watchdog feed (testing only)",
    )
    parser.add_argument(
        "--watchdog-heartbeat-interval",
        type=float,
        default=None,
        help="Idle heartbeat interval in seconds when watchdog is enabled",
    )
    parser.add_argument(
        "--decode-step-timeout",
        type=float,
        default=None,
        help="Maximum seconds for a single decode step. If exceeded, server is marked unhealthy and killed. Default: disabled. Recommended: 300.",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=DEFAULT_STARTUP_TIMEOUT_S,
        help="Maximum seconds from process launch to server ready (/health returns 200). If exceeded, the server exits with code 1. Default: 3600.",
    )
    parser.add_argument(
        "--startup-phase-timeout-scale",
        type=float,
        default=1.0,
        help="Scale every per-phase startup budget the startup phase watchdog "
             "enforces. A startup stuck in one phase past its budget is "
             "failed, with the stuck rank and phase logged first. Default: 1.0.",
    )
    parser.add_argument(
        "--max-pool-size",
        type=int,
        default=10240,
        help="Deprecated compatibility value; scheduling capacity is derived "
             "from --input-ids-pool-size-gb and model context. Default: 10240.",
    )
    parser.add_argument(
        "--input-ids-pool-size-gb",
        type=float,
        default=50.0,
        help="Fixed node-shared int32 input-id pool budget in GiB. "
             "Sequence capacity is derived from this budget. Default: 50.",
    )
    parser.add_argument(
        "--max-intake-capacity",
        type=int,
        default=1_000_000,
        help="Max total requests in the intake pool. Prevents OOM under high load. "
             "Default: 1000000. Set to 0 for unlimited (not recommended).",
    )
    parser.add_argument(
        "--enable-prepack",
        action="store_true",
        default=True,
        help="Enable prepack optimization for efficient prefill batching (default: enabled, recommended always on)",
    )
    parser.add_argument(
        "--host-kv-watermark",
        type=int,
        default=70,
        help="Host KV cache watermark percentage. When free slots exceed this threshold, prefill is prioritized (default: 70)",
    )
    parser.add_argument(
        "--enable-decode-preemption",
        action="store_true",
        default=True,
        help="Enable decode preemption. Interrupts decode to prefill new sequences when host KV is underutilized (default: enabled, recommended always on)",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Deployment prompt + completion limit (default: model context); -1 opts into startup auto-fit",
    )
    parser.add_argument(
        "--gpu-memory-frac",
        type=float,
        default=0.9,
        help="Fraction of GPU memory to use for KV cache. GPU KV cache size = GPU_mem * frac - model_size (default: 0.9)",
    )
    parser.add_argument(
        "--speculative-algorithm", choices=list_spec_algorithms(), default=None,
        help="Speculative provider; omitted selects vanilla per-step decoding",
    )
    parser.add_argument(
        "--speculative-draft-model", type=str, default=None,
        help="Local draft checkpoint directory or weights file with adjacent config.json; external providers only",
    )
    parser.add_argument(
        "--speculative-num-tokens", type=int, default=None,
        help="Required speculative draft depth, excluding the bonus token",
    )
    parser.add_argument(
        "--speculative-kda-checkpoint-budget-bytes", type=int, default=0,
        help="Per-rank KDA verification checkpoint byte budget; 0 selects readonly recompute",
    )
    parser.add_argument(
        "--decode-page-crossing-reserve", type=int, default=0,
        help="Exact decode admission crossing reserve (0 or 1 page)",
    )
    parser.add_argument(
        "--decode-schedule", default=None,
        help="Removed; decoding always uses the per-step overlapped scheduler",
    )
    for flag in ("--initial-gpu-page-buffer", "--extension-gpu-page-buffer", "--decision-frequency-pages"):
        parser.add_argument(
            flag, type=int, default=None,
            help="Removed; supplying this option is an error. Exact per-step admission is always active",
        )
    parser.add_argument(
        "--enable-ep-with-offloading",
        action="store_true",
        default=False,
        help="Enable Expert Parallelism with offloading mode (partial experts persistent on GPU)",
    )
    parser.add_argument(
        "--ep-offloading-ratio",
        type=float,
        default=0.0,
        help="Ratio of experts per layer to offload (0.0-1.0). E.g., 0.2 means 20%% of experts loaded/freed at runtime",
    )
    parser.add_argument(
        "--pre-dequantize-weights",
        action="store_true",
        default=False,
        help="Pre-dequantize MoE routed expert MXFP4 weights to BF16 at load time (higher HBM usage, lower compute overhead). Other weights are unaffected.",
    )
    parser.add_argument(
        "--parse-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Extract thinking/reasoning blocks from chat output into the "
             "reasoning_content field. Unset: the model's default (on for "
             "GPT-OSS, whose harmony channels are always parsed; off for "
             "every other model). --no-parse-thinking returns the raw "
             "decoded text, delimiters included, in content.",
    )
    parser.add_argument(
        "--parse-tool-call",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Extract tool call blocks from chat output into the tool_calls "
             "array. Unset: the model's default (on for GPT-OSS, off for "
             "every other model). --no-parse-tool-call leaves calls as raw "
             "text in content.",
    )
    cuda_graph_group = parser.add_mutually_exclusive_group()
    cuda_graph_group.add_argument(
        "--enable-cuda-graph",
        "--enable-cuda-graphs",
        action="store_true",
        dest="enable_cuda_graph",
        default=False,
        help="Enable CUDA graph capture for supported models (enables whole-model decode graphs where supported).",
    )
    cuda_graph_group.add_argument(
        "--disable-cuda-graphs",
        action="store_true",
        default=False,
        help="Disable decode CUDA graph capture",
    )
    parser.add_argument(
        "--glm5-disable-decode-host-kv-staging",
        action="store_true",
        default=False,
        help="DIAGNOSTIC: capture whole-model decode graphs without the "
        "per-layer host-KV staging copies. Decode tokens are never appended to "
        "host KV, so migration/recovery of decode tails is broken; benchmark "
        "A/B use only.",
    )
    parser.add_argument(
        "--debug-num-layers",
        type=int,
        default=None,
        help="INTERNAL: serve only the first N transformer layers for model "
        "bring-up iteration. Outputs are meaningless; the effective and full "
        "layer counts are reported in [SERVER_CONFIG] so the run cannot be "
        "recorded as an official result. Default: all "
        "layers.",
    )
    parser.add_argument(
        "--cuda-graph-max-bucket-size",
        type=int,
        default=128,
        help="Maximum batch size per rank for CUDA graph capture (default: 128). For whole-model graphs, this defines the top bucket; larger decode batches use eager fallback.",
    )
    parser.add_argument(
        "--cuda-graph-num-buckets",
        type=int,
        default=16,
        help="Maximum number of CUDA graph bucket sizes (default: 16; e.g. 7 with max bucket 64 for [1,2,4,8,16,32,64]).",
    )
    parser.add_argument(
        "--persistent-phase-instances",
        action="store_true",
        default=False,
        help="Build the prefill and decode model instances once and keep them, with their "
        "decode CUDA graphs, across phase switches; a switch only releases or refills the "
        "decode routed experts.",
    )
    parser.add_argument(
        "--detokenization-include-special-tokens",
        action="store_true",
        default=False,
        help="Include special tokens in detokenized output (default: off, special tokens stripped).",
    )
    # Dynamic host KV reservation
    parser.add_argument(
        "--host-kv-chunk-size",
        type=int,
        default=8192,
        help=(
            "Initial host-KV reservation chunk in tokens (default: 8192). "
            "The first pool init caps the effective chunk with its max output "
            "length; this sizes host-KV reservations only and does not override "
            "per-request max_completion_tokens. Later larger requests grow their "
            "own reservation up to their KV budget."
        ),
    )
    parser.add_argument(
        "--host-kv-eviction-watermark",
        type=int,
        default=10,
        help=(
            "[Deprecated] Ignored. Host-KV eviction is driven only by growth "
            "debt that free pages cannot cover; a free-page watermark no "
            "longer evicts active sequences."
        ),
    )
    parser.add_argument(
        "--enable-host-kv-eviction",
        action="store_true",
        default=False,
        help="[Deprecated] Host KV eviction is now always enabled. This flag is ignored.",
    )
    parser.add_argument(
        "--adaptive-chunk",
        action="store_true",
        default=True,
        help="Enable EMA-based adaptive chunk sizing (default: enabled)",
    )
    parser.add_argument(
        "--no-adaptive-chunk",
        action="store_true",
        default=False,
        help="Disable EMA-based adaptive chunk sizing (use static --host-kv-chunk-size)",
    )
    parser.add_argument(
        "--adaptive-chunk-min",
        type=int,
        default=1024,
        help="Minimum adaptive chunk size in tokens (default: 1024)",
    )
    parser.add_argument(
        "--adaptive-chunk-max",
        type=int,
        default=65536,
        help="Maximum adaptive chunk size in tokens (default: 65536)",
    )
    parser.add_argument(
        "--adaptive-chunk-ema-alpha",
        type=float,
        default=0.1,
        help="EMA smoothing factor for adaptive chunk sizing (default: 0.1)",
    )
    parser.add_argument(
        "--adaptive-chunk-multiplier",
        type=float,
        default=1.5,
        help="Headroom multiplier on EMA for adaptive chunk sizing (default: 1.5)",
    )
    # Batch output items, written per request as it finishes (crash-resilient)
    parser.add_argument(
        "--incremental-output-dir",
        type=str,
        default=None,
        help="Directory for the per-batch output JSONL, appended as each "
             "request finishes (crash-resilient). "
             "Default: {storage_path}/incremental/",
    )
    add_logging_args(parser)
    return parser


def cluster_fail_fast_enabled(args: ServerArgs) -> bool:
    """``--cluster-fail-fast`` as given, or its default for this node count."""
    if args.cluster_fail_fast is None:
        return args.nnodes > 1
    return bool(args.cluster_fail_fast)


def _supports_linear_decode_overrides(model_name: Optional[str]) -> bool:
    caps = get_model_launch_capabilities(model_name)
    return bool(
        caps.supports_distributed_weight_store
        and "linear.store_builder" in caps.multi_node_default_distributed_message
    )


def resolved_decode_custom_allreduce(args: ServerArgs) -> bool:
    """``--decode-custom-allreduce`` as given, or its planner default.

    The vLLM CustomAllreduce decode TP-sum transport is ON for eligible
    linear-attention models on a single node at world size 8 and OFF
    elsewhere. An explicit flag value wins (a forced ON on another layout
    is refused by name below).
    """
    if args.decode_custom_allreduce is not None:
        return bool(args.decode_custom_allreduce)
    return bool(
        args.nnodes == 1 and args.world_size == 8 and _supports_linear_decode_overrides(args.model)
    )


def resolved_decode_comm_backend(args: ServerArgs) -> str:
    """Resolve the concrete decode collective backend name."""
    explicit = args.decode_comm_backend
    if explicit is not None:
        if explicit not in ("nccl", "custom_ar", "mixed_comm"):
            raise ValueError(
                f"Unknown --decode-comm-backend {explicit!r}; expected one of "
                "('nccl', 'custom_ar', 'mixed_comm')"
            )
        if args.decode_custom_allreduce is True and explicit != "custom_ar":
            raise ValueError(
                f"--decode-comm-backend={explicit} contradicts "
                "--decode-custom-allreduce"
            )
        if args.decode_custom_allreduce is False and explicit == "custom_ar":
            raise ValueError(
                "--decode-comm-backend=custom_ar contradicts "
                "--no-decode-custom-allreduce"
            )
        return explicit
    return "custom_ar" if resolved_decode_custom_allreduce(args) else "nccl"


def validate_server_args(args: ServerArgs) -> None:
    """Validate parsed arguments."""
    _validate_timeout_numbers(args)
    reject_legacy_decode_options(args)
    flag = None
    for name, value in (("--num-kda-slots", args.num_kda_slots),
                        ("--planned-row-context", args.planned_row_context)):
        if value is not None:
            if value < 1:
                raise ValueError(f"{name} must be a positive integer")
            flag = name
    backend = resolved_decode_comm_backend(args)
    args.decode_comm_backend = backend
    args.decode_custom_allreduce = backend == "custom_ar"
    if backend in ("custom_ar", "mixed_comm"):
        flag = (
            "--decode-comm-backend=mixed_comm"
            if backend == "mixed_comm"
            else "--decode-custom-allreduce"
        )
        if args.nnodes != 1 or args.world_size != 8:
            raise RuntimeError(
                f"{flag} requires a single node with world size 8"
            )
    if flag is not None and not _supports_linear_decode_overrides(args.model):
        raise RuntimeError(f"{flag} requires a supported linear-attention model")

    lo, hi = PREFILL_WAVE_MICRO_BATCHES_RANGE
    if not lo <= int(args.prefill_wave_micro_batches) <= hi:
        raise ValueError(
            f"--prefill-wave-micro-batches {args.prefill_wave_micro_batches} is "
            f"outside the calibrated range [{lo}, {hi}]")
    # Checked first: naming both weight sources is a contradiction whatever
    # else is wrong with the launch.
    if args.distributed_weight_config is not None and args.replicated_weights:
        raise WeightSourceError(
            "--distributed-weight-config and --replicated-weights are "
            "contradictory: pick either the distributed host-weight store or "
            "the replicated parameter server, not both"
        )
    if args.numa_replicated_weights:
        raise WeightSourceError(
            "--numa-replicated-weights is reserved for multi-DP-island serving "
            "and not implemented yet; drop the flag (every launch today maps "
            "one parameter-server copy interleaved across its NUMA nodes)"
        )
    if args.decode_eplb_mode not in ("off", "fixed"):
        raise ValueError(
            f"--decode-eplb-mode must be 'off' or 'fixed', got "
            f"{args.decode_eplb_mode!r}"
        )
    if args.decode_eplb_map is not None:
        if args.decode_eplb_mode != "fixed":
            raise ValueError(
                "--decode-eplb-map requires --decode-eplb-mode fixed"
            )
        if not Path(args.decode_eplb_map).is_file():
            raise ValueError(
                f"--decode-eplb-map does not name an existing file: "
                f"{args.decode_eplb_map}"
            )
    # --debug-num-layers contradictions are checked before any deeper
    # validation of the named options: the combination is wrong whatever
    # their own contents are.
    if args.debug_num_layers is not None:
        if args.debug_num_layers < 1:
            raise ValueError(
                "--debug-num-layers must be a positive layer count; the "
                "model's own limit is enforced where its config is parsed "
                "(batchgen.config.layer_truncation)"
            )
        if args.distributed_weight_config is not None:
            raise ValueError(
                "--debug-num-layers cannot run with "
                "--distributed-weight-config: the distributed host-weight "
                "store is built and served at the checkpoint's full depth "
                "(store_builder K3_LAYERS, distributed_weight_daemon.cpp "
                "kLayers), so a truncated engine would disagree with the "
                "store's ingress schedule"
            )
        if args.enable_prefix_cache:
            raise ValueError(
                "--debug-num-layers cannot run with --enable-prefix-cache: "
                "the prefix pool checks the model depth against the "
                "release's full host-KV profile depth "
                "(prefill_engine._prefill_pool_layout), which a truncated "
                "model no longer matches"
            )
    if args.max_pool_size <= 0:
        raise ValueError("legacy non-pool mode was removed; --max-pool-size must be positive")
    if args.input_ids_pool_size_gb <= 0:
        raise ValueError("--input-ids-pool-size-gb must be positive")
    _validate_port_range("listen port", args.listen_port)
    _ensure_local_port_free(args.listen_port, "Listen")

    _, dist_port = parse_host_port(args.dist_init_addr)
    _validate_port_range("dist_init_addr port", dist_port)

    _validate_port_range("PyNccl base port", args.pynccl_port_base)
    if args.pynccl_port_span <= 0:
        raise ValueError("pynccl_port_span must be positive")
    pynccl_port_end = args.pynccl_port_base + args.pynccl_port_span
    if pynccl_port_end > 65536:
        raise ValueError("PyNccl port range must end at or before 65535")

    if args.nnodes > 1:
        # A restart is coordinated over this store, so a port that collides
        # with the rendezvous, the API, or the PyNccl range breaks the recovery
        # path only once a restart is attempted -- long after launch.
        if not args.restart_control_addr:
            raise ValueError(
                "--nnodes > 1 requires a restart_control_addr (host:port)"
            )
        _, control_port = parse_host_port(args.restart_control_addr)
        _validate_port_range(
            "restart_control_addr port (default: the dist_init_addr port + 1)",
            control_port,
        )
        if control_port in (args.listen_port, dist_port):
            raise ValueError(
                "restart_control_addr port must differ from the listen port "
                "and the dist_init_addr port"
            )
        if control_port in range(args.pynccl_port_base, pynccl_port_end):
            raise ValueError(
                "restart_control_addr port must not fall inside "
                "[pynccl_port_base, pynccl_port_base + pynccl_port_span)"
            )

    if args.cluster_fail_fast and args.nnodes == 1:
        raise ValueError(
            "--cluster-fail-fast needs --nnodes > 1: a single node has no "
            "peer to fail together with"
        )
    args.cluster_fail_fast = cluster_fail_fast_enabled(args)

    if args.nnodes > 1 and args.node_rank == 0:
        _ensure_local_port_free(dist_port, "dist_init_addr")
        _ensure_local_port_free(control_port, "restart_control_addr")
    if args.world_size > 1 and args.node_rank == 0:
        _ensure_local_port_free(args.pynccl_port_base, "PyNccl")

    if args.nnodes <= 0:
        raise ValueError("nnodes must be positive")
    if args.world_size <= 0:
        raise ValueError("world_size must be positive")
    if args.world_size % args.nnodes != 0:
        raise ValueError("world_size must be divisible by nnodes")
    if args.node_rank < 0 or args.node_rank >= args.nnodes:
        raise ValueError("node_rank must be in [0, nnodes)")
    if args.host_kv_cache_size is None:
        raise ValueError(
            "--host-kv-cache-size is required: the size (in GB) of the host-side "
            "KV-cache pool the engine uses for KV offload (e.g. --host-kv-cache-size 64)."
        )
    if args.host_kv_cache_size <= 0:
        raise ValueError("--host-kv-cache-size must be a positive number of GB")
    if args.enable_prefix_cache:
        from batchgen.prefix_reuse.config import (
            prefix_reuse_supports_resident_ep,
            require_prefix_cache_model_support,
        )

        ensure_kv_catalog_initialized()
        model_type = require_prefix_cache_model_support(args.model)
        if (
            args.prefill_moe_mode == "resident_ep"
            and not prefix_reuse_supports_resident_ep(model_type)
        ):
            # Models that do not synchronize per-chunk EP row counts on the
            # prefix-pool path cannot combine resident_ep with prefix reuse.
            raise ValueError(
                "--prefill-moe-mode resident_ep cannot run with "
                "--enable-prefix-cache: the prefill prefix pool runs per DP "
                "rank, but every resident-EP prefill pass joins EP-world "
                "collectives. Use the default streamed prefill with the "
                "prefix cache, or drop --enable-prefix-cache."
            )
        if args.decode_attention_cp:
            # Prefill and Host-KV prefix reuse runs per DP rank over global
            # Host page ids and stays active under decode context parallel.
            pass
    if args.cuda_graph_max_bucket_size <= 0 or args.cuda_graph_num_buckets <= 0:
        raise ValueError("--cuda-graph-max-bucket-size and --cuda-graph-num-buckets must be positive")
    validate_shared_runtime_capability(args)
    launch_caps = get_model_launch_capabilities(args.model)
    if args.distributed_weight_config is not None:
        _validate_distributed_weight_source(args)
    elif launch_caps.default_multi_node_distributed_weights and args.nnodes > 1:
        if not args.replicated_weights:
            raise WeightSourceError(
                launch_caps.multi_node_default_distributed_message
            )
    elif args.replicated_weights:
        raise WeightSourceError(launch_caps.replicated_weights_refusal_message)
    if args.watchdog_heartbeat_interval is not None and args.watchdog_timeout is None:
        raise ValueError("watchdog_heartbeat_interval requires watchdog_timeout")
    if args.watchdog_test_stuck_time > 0 and args.watchdog_timeout is None:
        raise ValueError("watchdog_test_stuck_time requires watchdog_timeout")
    _require_finite_number(args.host_kv_watermark, "host_kv_watermark", allow_zero=True)
    if args.host_kv_watermark > 100:
        raise ValueError("host_kv_watermark must be between 0 and 100")
    if args.max_model_len is not None and args.max_model_len != -1 and args.max_model_len < 2:
        raise ValueError("max_model_len must be at least 2, or -1 for auto-fit")
    _require_finite_number(args.gpu_memory_frac, "gpu_memory_frac")
    if args.gpu_memory_frac > 1.0:
        raise ValueError("gpu_memory_frac must be between 0 and 1.0")
    validate_decode_options(
        speculative_algorithm=args.speculative_algorithm,
        speculative_draft_model=args.speculative_draft_model,
        speculative_num_tokens=args.speculative_num_tokens,
        decode_page_crossing_reserve=args.decode_page_crossing_reserve,
    )
    # Resolve checkpoint metadata before workers, weight stores or CUDA start.
    # Workers resolve again from their own filesystem before building a model.
    resolve_serving_spec_settings(
        model_name=args.model, algorithm=args.speculative_algorithm,
        draft_path=args.speculative_draft_model, num_tokens=args.speculative_num_tokens,
        kda_checkpoint_budget_bytes=args.speculative_kda_checkpoint_budget_bytes,
        kv_dtype=args.kv_dtype,
    )
    if args.ep_offloading_ratio < 0.0 or args.ep_offloading_ratio > 1.0:
        raise ValueError("ep_offloading_ratio must be between 0.0 and 1.0")
    if args.ep_offloading_ratio > 0.0 and not args.enable_ep_with_offloading:
        raise ValueError(
            "ep_offloading_ratio > 0 requires --enable-ep-with-offloading"
        )
    if args.host_kv_chunk_size <= 0:
        raise ValueError("host_kv_chunk_size must be positive")
    # host_kv_eviction_watermark is deprecated and ignored: accept any value so
    # existing launch scripts keep working.
    if args.adaptive_chunk_min <= 0:
        raise ValueError("adaptive_chunk_min must be positive")
    if args.adaptive_chunk_max < args.adaptive_chunk_min:
        raise ValueError("adaptive_chunk_max must be >= adaptive_chunk_min")
    if args.adaptive_chunk_ema_alpha <= 0 or args.adaptive_chunk_ema_alpha > 1.0:
        raise ValueError("adaptive_chunk_ema_alpha must be in (0, 1]")
    if args.adaptive_chunk_multiplier <= 0:
        raise ValueError("adaptive_chunk_multiplier must be positive")
    args.storage_path.mkdir(parents=True, exist_ok=True)


def validate_shared_runtime_capability(args: ServerArgs) -> None:
    """Validate graph policy in both modes and shared-host isolation when requested."""
    if args.enable_cuda_graph and args.disable_cuda_graphs:
        raise ValueError("--enable-cuda-graph conflicts with --disable-cuda-graphs")
    require_cuda_graph_flag_supported(
        args.model, enable_cuda_graph=args.enable_cuda_graph
    )
    if args.runtime_mode == "exclusive":
        if args.lane_lease_manifest_fd is not None:
            raise ValueError(
                "--lane-lease-manifest-fd requires --runtime-mode shared"
            )
        return
    if args.runtime_mode != "shared":
        raise ValueError("runtime_mode must be 'exclusive' or 'shared'")
    if args.lane_lease_manifest_fd is None or args.lane_lease_manifest_fd < 0:
        raise ValueError("shared mode requires --lane-lease-manifest-fd")
    launch_caps = get_model_launch_capabilities(args.model)
    if not launch_caps.supports_shared_runtime:
        raise ValueError(launch_caps.shared_runtime_refusal_message)
    if args.nnodes != 1 or args.node_rank != 0:
        raise ValueError("shared mode requires one node with node_rank 0")
    if args.world_size not in {1, 2, 4, 8}:
        raise ValueError("shared mode world_size must be one of 1, 2, 4, or 8")
    if args.fast_init or args.enable_hugetlbfs or args.enable_deepep:
        raise ValueError(
            "shared mode rejects fast-init, hugetlbfs, and DeepEP"
        )
    if args.enable_ep_with_offloading and not launch_caps.supports_ep_offloading_in_shared:
        raise ValueError(
            f"shared mode rejects EP offloading for this model {args.model!r} (--enable-ep-with-offloading)"
        )
    if args.watchdog_timeout is not None or args.decode_step_timeout is not None:
        raise ValueError(
            "shared mode rejects watchdogs that signal a parent PID"
        )
    if args.distributed_weight_config is not None:
        raise ValueError("shared mode rejects distributed host weights")
    if args.cache_dir is None or args.converted_ckpt_dir is None:
        raise ValueError(
            "shared mode requires explicit cache_dir and converted_ckpt_dir"
        )
    storage_path = Path(args.storage_path).expanduser().resolve()
    if storage_path == _default_storage_path().resolve():
        raise ValueError("shared mode requires an explicit storage_path")
    _, dist_port = parse_host_port(args.dist_init_addr)
    pynccl_ports = range(
        args.pynccl_port_base,
        args.pynccl_port_base + args.pynccl_port_span,
    )
    if args.listen_port == dist_port:
        raise ValueError("shared mode listen and distributed ports must differ")
    if args.world_size > 1 and (
        args.listen_port in pynccl_ports or dist_port in pynccl_ports
    ):
        raise ValueError("shared mode communication port allocations overlap")
    incremental_path = Path(args.incremental_output_dir).expanduser().resolve()
    if not incremental_path.is_relative_to(storage_path):
        raise ValueError(
            "shared mode incremental_output_dir must be within storage_path"
        )


def prepare_server_args(argv: Optional[list[str]] = None) -> ServerArgs:
    """Parse CLI arguments and return a validated ServerArgs."""
    parser = _build_parser()
    parsed = parser.parse_args(argv)

    # Reject invalid CLI numbers even when --no-watchdog overrides the budget.
    _validate_timeout_numbers(parsed)

    # Handle watchdog disable options
    watchdog_timeout = parsed.watchdog_timeout
    if getattr(parsed, 'no_watchdog', False) or watchdog_timeout == 0:
        watchdog_timeout = None

    server_args = ServerArgs(
        model=parsed.model,
        instance_id=parsed.instance_id,
        runtime_mode=parsed.runtime_mode,
        lane_lease_manifest_fd=parsed.lane_lease_manifest_fd,
        listen_ip=parsed.listen_ip,
        listen_port=parsed.listen_port,
        cache_dir=parsed.cache_dir,
        converted_ckpt_dir=parsed.converted_ckpt_dir,
        distributed_weight_config=parsed.distributed_weight_config,
        replicated_weights=parsed.replicated_weights,
        numa_replicated_weights=parsed.numa_replicated_weights,
        enable_hugetlbfs=parsed.enable_hugetlbfs,
        fast_init=parsed.fast_init,
        dist_init_addr=parsed.dist_init_addr,
        restart_control_addr=parsed.restart_control_addr,
        cluster_fail_fast=parsed.cluster_fail_fast,
        pynccl_port_base=parsed.pynccl_port_base,
        pynccl_port_span=parsed.pynccl_port_span,
        kv_dtype=parsed.kv_dtype,
        host_kv_cache_size=parsed.host_kv_cache_size,
        glm5_disable_decode_host_kv_staging=parsed.glm5_disable_decode_host_kv_staging,
        enable_prefix_cache=parsed.enable_prefix_cache,
        prefix_cache_debug_stats=parsed.prefix_cache_debug_stats,
        shared_prefix_admission=parsed.shared_prefix_admission,
        gpu_arch=parsed.gpu_arch,
        nnodes=parsed.nnodes,
        node_rank=parsed.node_rank,
        world_size=parsed.world_size,
        storage_path=parsed.storage_path,
        save_result=parsed.save_result,
        watchdog_timeout=watchdog_timeout,
        watchdog_test_stuck_time=parsed.watchdog_test_stuck_time,
        watchdog_heartbeat_interval=parsed.watchdog_heartbeat_interval,
        enable_prepack=True,  # Always enabled, recommended for all use cases
        host_kv_watermark=parsed.host_kv_watermark,
        enable_decode_preemption=True,  # Always enabled, recommended for all use cases
        gpu_memory_frac=parsed.gpu_memory_frac,
        max_model_len=parsed.max_model_len,
        speculative_algorithm=parsed.speculative_algorithm,
        speculative_draft_model=parsed.speculative_draft_model,
        speculative_num_tokens=parsed.speculative_num_tokens,
        speculative_kda_checkpoint_budget_bytes=parsed.speculative_kda_checkpoint_budget_bytes,
        decode_page_crossing_reserve=parsed.decode_page_crossing_reserve,
        initial_gpu_page_buffer=parsed.initial_gpu_page_buffer,
        extension_gpu_page_buffer=parsed.extension_gpu_page_buffer,
        decision_frequency_pages=parsed.decision_frequency_pages,
        decode_schedule=parsed.decode_schedule,
        enable_ep_with_offloading=parsed.enable_ep_with_offloading,
        ep_offloading_ratio=parsed.ep_offloading_ratio,
        parse_thinking=parsed.parse_thinking,
        parse_tool_call=parsed.parse_tool_call,
        pre_dequantize_weights=parsed.pre_dequantize_weights,
        enable_deepep=parsed.enable_deepep,
        prefill_moe_mode=parsed.prefill_moe_mode,
        decode_eplb_mode=parsed.decode_eplb_mode,
        decode_eplb_map=parsed.decode_eplb_map,
        k3_moe_decode_impl=parsed.k3_moe_decode_impl,
        num_kda_slots=parsed.num_kda_slots,
        planned_row_context=parsed.planned_row_context,
        expert_weight_layout=parsed.expert_weight_layout,
        prefill_attention_tp=parsed.prefill_attention_tp,
        prefill_moe_ep=parsed.prefill_moe_ep,
        prefill_moe_tp=parsed.prefill_moe_tp,
        prefill_wave_micro_batches=parsed.prefill_wave_micro_batches,
        decode_attention_tp=parsed.decode_attention_tp,
        decode_moe_ep=parsed.decode_moe_ep,
        decode_moe_tp=parsed.decode_moe_tp,
        decode_attention_cp=parsed.decode_attention_cp,
        decode_custom_allreduce=parsed.decode_custom_allreduce,
        decode_comm_backend=parsed.decode_comm_backend,
        prefix_rank_assignment_mode=parsed.prefix_rank_assignment_mode,
        prefix_rank_cost_profile=parsed.prefix_rank_cost_profile,
        debug_num_layers=parsed.debug_num_layers,
        enable_cuda_graph=parsed.enable_cuda_graph,
        disable_cuda_graphs=parsed.disable_cuda_graphs,
        cuda_graph_max_bucket_size=parsed.cuda_graph_max_bucket_size,
        cuda_graph_num_buckets=parsed.cuda_graph_num_buckets,
        persistent_phase_instances=parsed.persistent_phase_instances,
        detokenization_include_special_tokens=parsed.detokenization_include_special_tokens,
        host_kv_chunk_size=parsed.host_kv_chunk_size,
        host_kv_eviction_watermark=parsed.host_kv_eviction_watermark,
        enable_host_kv_eviction=parsed.enable_host_kv_eviction,
        adaptive_chunk=not getattr(parsed, 'no_adaptive_chunk', False),
        adaptive_chunk_min=parsed.adaptive_chunk_min,
        adaptive_chunk_max=parsed.adaptive_chunk_max,
        adaptive_chunk_ema_alpha=parsed.adaptive_chunk_ema_alpha,
        adaptive_chunk_multiplier=parsed.adaptive_chunk_multiplier,
        incremental_output_dir=parsed.incremental_output_dir,
        decode_step_timeout=parsed.decode_step_timeout,
        startup_timeout=parsed.startup_timeout,
        startup_phase_timeout_scale=parsed.startup_phase_timeout_scale,
        max_pool_size=parsed.max_pool_size,
        input_ids_pool_size_gb=parsed.input_ids_pool_size_gb,
        max_intake_capacity=parsed.max_intake_capacity,
        # Resolved against the launch directory, so a spawned worker or a
        # later chdir names the same directory.
        log_dir=resolve_log_dir(parsed.log_dir),
        log_level=parsed.log_level,
    )
    server_args.resolve_paths()
    validate_server_args(server_args)
    return server_args
