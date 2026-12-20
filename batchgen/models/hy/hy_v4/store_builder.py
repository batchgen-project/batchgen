"""Build the HY4-A49B compact distributed host-weight store.

Each node of a multi-node HY4-A49B deployment holds a single ``store.bin`` that
carries EVERY replicated tensor (skeleton, attention, full-layer indexers, and
shared experts) plus ONLY the routed experts owned by that node
(``n_routed_experts // num_nodes`` per sparse MoE layer), and a ``metadata.tsv``
describing every tensor of every node in the exact row format read by
``Weights_Storage::InitDistributed`` and ``distributed_weight_daemon.cpp``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shlex
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from batchgen.contracts.server_launch import (
    DistributedWeightStorePreflightRequest,
)
from batchgen.models.composition import (
    get_distributed_weight_store_adapter,
    verify_published_distributed_weight_store,
)

from .config import load_checkpoint_config
from .hy_v4_publication import build_publication_manifest

logger = logging.getLogger(__name__)

MODULE_CONTRACT = {
    "purpose": "Build and verify compact per-node distributed host-weight stores for HY4-A49B.",
    "state_lifetime": "stateless",
    "owned_mutable_state": [],
    "allowed_collaborators": [
        "batchgen/models/hy/hy_v4/",
        "batchgen/models/composition.py",
        "batchgen/contracts/server_launch.py",
    ],
}

BUILDER_MODULE = "batchgen.models.hy.hy_v4.store_builder"
HY4_WORKERS_PER_NODE = 8
HY4_DEFAULT_SUPERCHUNK = 8
HY4_DEFAULT_DEPTH = 32
HY4_DEFAULT_OUTSTANDING = 8
_EXPERT_TENSOR_ORDER = ("gate_proj.weight", "up_proj.weight", "down_proj.weight")


# Writer constants for the server's distributed-store v2 wire format.
MANIFEST_FORMAT = "batchgen.kimi_k3.distributed_store_manifest"
MANIFEST_FORMAT_VERSION = 2
STORE_BUILDER_VERSION = 2
STORE_PAGE_BYTES = 4096
SEGMENT_TARGET_BYTES = 1 << 30
HASH_ALGORITHM = "blake2b-128"
SKELETON_MODULE_KEY = "__skeleton__"
REPLICATED_OWNER = -1
DISTRIBUTED_NODE_COUNTS = (2, 4)
DEFAULT_BASE_PORT = 26000
DEFAULT_RAIL_DEVICES = tuple(f"mlx5_bond_{index}:1" for index in range(1, 9))
DEFAULT_STORE_STAGING_DIR = "/dev/shm/batchgen-weight-stores"
STORE_RESIDENCIES = ("run", "resident")
WEIGHT_TRANSPORTS = ("host_rdma", "hierarchical_gdr")


class HyV4StoreBuilderError(RuntimeError):
    """A converted checkpoint cannot be published under the HY4 store layout."""


def _digest():
    return hashlib.blake2b(digest_size=16)


def _digest_bytes(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def _checkpoint_fingerprint(directory: Path, sidecar_count: int) -> str:
    """Hash publication-validated sidecars and payload lengths in wire order."""
    paths = sorted(directory.glob("*.json"))
    if len(paths) != sidecar_count:
        raise HyV4StoreBuilderError("Converted checkpoint sidecars disagree with publication")
    digest = _digest()
    for path in paths:
        raw = path.read_bytes()
        filename = json.loads(raw)["file_name"]
        size = (directory / filename).stat().st_size
        digest.update(
            f"{path.name}\0{_digest_bytes(raw)}\0{filename}\0{size}\n".encode()
        )
    return digest.hexdigest()


def _round_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


@dataclass(frozen=True)
class HyV4StoreRecord:
    """One tensor row in the compact HY4 distributed weight store."""

    index: int
    module_key: str
    tensor_key: str
    owner: int
    compact_offset: int
    byte_size: int
    dtype: str
    shape: Tuple[int, ...]
    source_bin: Path
    source_offset: int


@dataclass(frozen=True)
class HyV4StorePlan:
    """Complete deterministic layout for one node's HY4 distributed store."""

    converted_ckpt: Path
    cache_dir: Path
    num_nodes: int
    node_rank: int
    n_moe_layers: int
    first_moe_layer: int
    n_experts: int
    experts_per_owner: int
    replicated_bytes: int
    module_bytes: int
    store_bytes: int
    records: Tuple[HyV4StoreRecord, ...]
    local_records: Tuple[HyV4StoreRecord, ...]
    sidecar_count: int


def _routed_expert_coords(module_key: str) -> Optional[Tuple[int, int]]:
    prefix = "routed_expert_"
    if not module_key.startswith(prefix):
        return None
    layer_str, sep, expert_str = module_key[len(prefix) :].partition("_")
    if not sep or not layer_str.isdigit() or not expert_str.isdigit():
        return None
    return int(layer_str), int(expert_str)


def build_hy4_store_plan(
    converted_ckpt: Path,
    cache_dir: Path,
    num_nodes: int,
    node_rank: int,
    *,
    validate_converted: bool = True,
    publication: bool = True,
) -> HyV4StorePlan:
    """Compute the exact compact store layout from HY4's PublicationManifest."""
    converted_ckpt = Path(converted_ckpt)
    cache_dir = Path(cache_dir)
    if num_nodes not in DISTRIBUTED_NODE_COUNTS:
        raise HyV4StoreBuilderError(
            f"num_nodes must be one of {DISTRIBUTED_NODE_COUNTS}; got {num_nodes}"
        )
    if node_rank not in range(num_nodes):
        raise HyV4StoreBuilderError(
            f"node_rank must be in [0, {num_nodes}); got {node_rank}"
        )

    cfg = load_checkpoint_config(cache_dir, publication=publication)
    n_experts = int(cfg.n_routed_experts)
    first_moe = int(cfg.first_k_dense_replace)
    n_moe_layers = int(cfg.num_hidden_layers) - first_moe
    if first_moe != 1:
        raise HyV4StoreBuilderError(
            f"HY4 distributed store requires first_k_dense_replace=1; got {first_moe}"
        )
    if n_experts <= 0 or n_experts % (num_nodes * HY4_WORKERS_PER_NODE) != 0:
        raise HyV4StoreBuilderError(
            f"HY4 n_routed_experts={n_experts} must divide evenly across "
            f"{num_nodes * HY4_WORKERS_PER_NODE} world ranks"
        )
    experts_per_owner = n_experts // num_nodes

    pub = build_publication_manifest(cache_dir, cfg)
    if validate_converted:
        pub.validate_converted(converted_ckpt)

    replicated_items: List[Tuple[str, str, Path, int, int, str, Tuple[int, ...]]] = []
    routed_items: Dict[Tuple[int, int], Dict[str, Tuple[Path, int, int, str, Tuple[int, ...]]]] = {}

    for shard in pub.shards:
        bin_path = converted_ckpt / shard.bin_name
        for name, record in shard.records.items():
            t = record.tensor
            if record.module_key is None:
                replicated_items.append(
                    (
                        SKELETON_MODULE_KEY,
                        name,
                        bin_path,
                        t.offset,
                        t.byte_size,
                        t.dtype,
                        t.shape,
                    )
                )
            elif record.module_key.startswith("expert_"):
                # Skip legacy aliases; canonical routed_expert_* and shared_expert_*
                # carry every expert tensor once with zero overlap.
                continue
            elif record.module_key.startswith("routed_expert_"):
                coords = _routed_expert_coords(record.module_key)
                if coords is None:
                    raise HyV4StoreBuilderError(
                        f"unexpected routed expert module key {record.module_key!r}"
                    )
                routed_items.setdefault(coords, {})[str(record.tensor_key)] = (
                    bin_path,
                    t.offset,
                    t.byte_size,
                    t.dtype,
                    t.shape,
                )
            else:
                replicated_items.append(
                    (
                        str(record.module_key),
                        str(record.tensor_key),
                        bin_path,
                        t.offset,
                        t.byte_size,
                        t.dtype,
                        t.shape,
                    )
                )

    # Sort replicated records deterministically: FP32 first for element alignment,
    # then by (module_key, tensor_key).
    replicated_items.sort(
        key=lambda item: (0 if item[5] == "float32" else 1, item[0], item[1])
    )

    expected_coords = {
        (layer, expert)
        for layer in range(first_moe, first_moe + n_moe_layers)
        for expert in range(n_experts)
    }
    if set(routed_items.keys()) != expected_coords:
        missing = sorted(expected_coords - set(routed_items.keys()))
        extra = sorted(set(routed_items.keys()) - expected_coords)
        raise HyV4StoreBuilderError(
            f"HY4 routed expert coverage mismatch: missing={missing[:5]}, extra={extra[:5]}"
        )

    tensor_order = _EXPERT_TENSOR_ORDER
    if cfg.quantization == "fp8":
        tensor_order += tuple(name + "_scale_inv" for name in _EXPERT_TENSOR_ORDER)
    module_bytes_set = set()
    for coords in sorted(expected_coords):
        tensors = routed_items[coords]
        if tuple(sorted(tensors.keys())) != tuple(sorted(tensor_order)):
            raise HyV4StoreBuilderError(
                f"HY4 routed expert {coords} has unexpected tensors {sorted(tensors.keys())}"
            )
        mod_bytes = sum(tensors[k][2] for k in tensor_order)
        module_bytes_set.add(mod_bytes)
    if len(module_bytes_set) != 1:
        raise HyV4StoreBuilderError(
            f"HY4 routed expert module_bytes are not uniform: {sorted(module_bytes_set)}"
        )
    module_bytes = next(iter(module_bytes_set))
    # BF16 expert payloads are exact 4096-byte multiples; FP8 adds compact FP32
    # block-scale tails (e.g. 9,216 B) that are not 4096-aligned, which is safe
    # because the native Weights_Storage / distributed_weight_daemon mmap reader
    # indexes offsets byte-granularly without O_DIRECT alignment requirements.
    if cfg.quantization == "bf16" and module_bytes % STORE_PAGE_BYTES != 0:
        raise HyV4StoreBuilderError(
            f"HY4 routed expert module_bytes={module_bytes} must be a multiple of "
            f"{STORE_PAGE_BYTES}"
        )

    records: List[HyV4StoreRecord] = []
    local_records: List[HyV4StoreRecord] = []
    cursor = 0
    row_index = 0

    for module_key, tensor_key, bin_path, src_off, nbytes, dtype, shape in replicated_items:
        rec = HyV4StoreRecord(
            index=row_index,
            module_key=module_key,
            tensor_key=tensor_key,
            owner=REPLICATED_OWNER,
            compact_offset=cursor,
            byte_size=nbytes,
            dtype=dtype,
            shape=shape,
            source_bin=bin_path,
            source_offset=src_off,
        )
        records.append(rec)
        local_records.append(rec)
        cursor += nbytes
        row_index += 1

    replicated_bytes = _round_up(cursor, STORE_PAGE_BYTES)

    for layer in range(first_moe, first_moe + n_moe_layers):
        for expert in range(n_experts):
            owner = expert // experts_per_owner
            local_slot = expert % experts_per_owner
            module_base = (
                replicated_bytes
                + ((layer - first_moe) * experts_per_owner + local_slot) * module_bytes
            )
            mod_cursor = module_base
            tensors = routed_items[(layer, expert)]
            module_key = f"routed_expert_{layer}_{expert}"
            for tensor_key in tensor_order:
                bin_path, src_off, nbytes, dtype, shape = tensors[tensor_key]
                rec = HyV4StoreRecord(
                    index=row_index,
                    module_key=module_key,
                    tensor_key=tensor_key,
                    owner=owner,
                    compact_offset=mod_cursor,
                    byte_size=nbytes,
                    dtype=dtype,
                    shape=shape,
                    source_bin=bin_path,
                    source_offset=src_off,
                )
                records.append(rec)
                if owner == node_rank:
                    local_records.append(rec)
                mod_cursor += nbytes
                row_index += 1

    store_bytes = replicated_bytes + n_moe_layers * experts_per_owner * module_bytes
    local_records.sort(key=lambda r: r.compact_offset)

    return HyV4StorePlan(
        converted_ckpt=converted_ckpt,
        cache_dir=cache_dir,
        num_nodes=num_nodes,
        node_rank=node_rank,
        n_moe_layers=n_moe_layers,
        first_moe_layer=first_moe,
        n_experts=n_experts,
        experts_per_owner=experts_per_owner,
        replicated_bytes=replicated_bytes,
        module_bytes=module_bytes,
        store_bytes=store_bytes,
        records=tuple(records),
        local_records=tuple(local_records),
        sidecar_count=len(pub.shards),
    )


def render_metadata_tsv(plan: HyV4StorePlan) -> bytes:
    lines = [
        f"H\tv1\t{plan.num_nodes}\t{plan.node_rank}\t{plan.store_bytes}\t"
        f"{plan.replicated_bytes}\t{plan.module_bytes}"
    ]
    for rec in plan.records:
        lines.append(
            f"T\t{rec.index}\t{rec.module_key}\t{rec.tensor_key}\t{rec.owner}\t"
            f"{rec.compact_offset}\t{rec.byte_size}\t{rec.dtype}\t"
            f"{json.dumps(list(rec.shape), separators=(',', ':'))}"
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _plan_segments(plan: HyV4StorePlan) -> List[List[HyV4StoreRecord]]:
    segments: List[List[HyV4StoreRecord]] = []
    current: List[HyV4StoreRecord] = []
    current_bytes = 0
    for rec in plan.local_records:
        if current and current_bytes + rec.byte_size > SEGMENT_TARGET_BYTES:
            segments.append(current)
            current = []
            current_bytes = 0
        current.append(rec)
        current_bytes += rec.byte_size
    if current:
        segments.append(current)
    return segments


def _copy_and_hash_record(
    rec: HyV4StoreRecord,
    dst_fd: int,
    read_buffer_bytes: int,
) -> bytes:
    hasher = _digest()
    src_fd = os.open(rec.source_bin, os.O_RDONLY)
    try:
        remaining = rec.byte_size
        src_off = rec.source_offset
        dst_off = rec.compact_offset
        while remaining > 0:
            chunk = os.pread(src_fd, min(read_buffer_bytes, remaining), src_off)
            if not chunk:
                raise EOFError(
                    f"short read on {rec.source_bin} at {src_off} "
                    f"(remaining {remaining} B)"
                )
            hasher.update(chunk)
            written = 0
            while written < len(chunk):
                n = os.pwrite(dst_fd, chunk[written:], dst_off + written)
                if n <= 0:
                    raise OSError(f"short pwrite at {dst_off + written}")
                written += n
            src_off += len(chunk)
            dst_off += len(chunk)
            remaining -= len(chunk)
    finally:
        os.close(src_fd)
    return hasher.digest()


def _copy_segment(
    segment: Sequence[HyV4StoreRecord],
    dst_fd: int,
    read_buffer_bytes: int,
) -> Dict[str, Any]:
    digests = [
        _copy_and_hash_record(rec, dst_fd, read_buffer_bytes)
        for rec in segment
    ]
    return {
        "offset": segment[0].compact_offset,
        "bytes": sum(rec.byte_size for rec in segment),
        "tensors": len(segment),
        "digest": _digest_bytes(b"".join(digests)),
    }


def _verify_segment(
    hash_store_segment,
    store_path: Path,
    segment: Sequence[HyV4StoreRecord],
    expected_digest: str,
    read_buffer_bytes: int,
) -> None:
    spans = [
        (rec.index, rec.compact_offset, rec.byte_size) for rec in segment
    ]
    fd = os.open(store_path, os.O_RDONLY)
    try:
        actual = hash_store_segment(fd, spans, read_buffer_bytes)
    finally:
        os.close(fd)
    if actual != expected_digest:
        raise HyV4StoreBuilderError(
            f"verification digest mismatch for segment at {segment[0].compact_offset}: "
            f"expected {expected_digest}, got {actual}"
        )


def build_hy4_distributed_store(
    *,
    converted_ckpt: Path,
    cache_dir: Path,
    output_dir: Path,
    num_nodes: int,
    node_rank: int,
    node_ips: Sequence[str],
    daemon_socket: Optional[str] = None,
    summary_path: Optional[str] = None,
    base_port: int = DEFAULT_BASE_PORT,
    transport: str = "hierarchical_gdr",
    rail_devices: Optional[Sequence[str]] = None,
    store_residency: Optional[str] = "resident",
    store_staging_dir: Optional[str] = DEFAULT_STORE_STAGING_DIR,
    workers: int = 16,
    read_buffer_bytes: Optional[int] = None,
    verify: bool = True,
    publication: bool = True,
) -> Path:
    """Build, verify, and atomically publish one node's HY4 distributed store."""
    if transport not in WEIGHT_TRANSPORTS:
        raise ValueError(f"transport must be one of {WEIGHT_TRANSPORTS}; got {transport!r}")
    if store_residency is not None and store_residency not in STORE_RESIDENCIES:
        raise ValueError(
            f"store_residency must be one of {STORE_RESIDENCIES}; got {store_residency!r}"
        )
    if len(node_ips) != num_nodes:
        raise ValueError(f"expected {num_nodes} node_ips, got {len(node_ips)}")

    adapter = get_distributed_weight_store_adapter()
    if read_buffer_bytes is None:
        read_buffer_bytes = adapter.default_read_buffer_bytes
    if read_buffer_bytes <= 0:
        raise ValueError("read_buffer_bytes must be positive")
    t0 = time.monotonic()
    plan = build_hy4_store_plan(
        converted_ckpt,
        cache_dir,
        num_nodes,
        node_rank,
        publication=publication,
    )
    fingerprint = _checkpoint_fingerprint(Path(converted_ckpt), plan.sidecar_count)
    config_path = Path(cache_dir).absolute() / "config.json"
    cfg_id = {"path": str(config_path), "digest": _digest_bytes(config_path.read_bytes())}

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_final = output_dir / adapter.manifest_file_name
    if manifest_final.exists():
        manifest_final.unlink()

    staging = Path(tempfile.mkdtemp(prefix=".hy4-store-build-", dir=str(output_dir)))
    try:
        store_tmp = staging / adapter.store_file_name
        dst_fd = os.open(store_tmp, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            os.ftruncate(dst_fd, plan.store_bytes)
            segments = _plan_segments(plan)
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                segment_entries = list(
                    pool.map(
                        lambda seg: _copy_segment(seg, dst_fd, read_buffer_bytes),
                        segments,
                    )
                )
            os.fsync(dst_fd)
        finally:
            os.close(dst_fd)

        if verify:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futs = [
                    pool.submit(
                        _verify_segment,
                        adapter.hash_store_segment,
                        store_tmp,
                        seg,
                        entry["digest"],
                        read_buffer_bytes,
                    )
                    for seg, entry in zip(segments, segment_entries)
                ]
                for fut in futs:
                    fut.result()

        metadata_bytes = render_metadata_tsv(plan)
        metadata_tmp = staging / adapter.metadata_file_name
        metadata_tmp.write_bytes(metadata_bytes)

        store_final = output_dir / adapter.store_file_name
        metadata_final = output_dir / adapter.metadata_file_name
        config_final = output_dir / f"node{node_rank}.json"

        config: Dict[str, Any] = {
            "node_rank": node_rank,
            "num_nodes": num_nodes,
            "node_ips": list(node_ips),
            "workers": HY4_WORKERS_PER_NODE,
            "num_moe_layers": plan.n_moe_layers,
            "num_experts": plan.n_experts,
            "worker_sharded": True,
            "depth": HY4_DEFAULT_DEPTH,
            "superchunk": HY4_DEFAULT_SUPERCHUNK,
            "outstanding": HY4_DEFAULT_OUTSTANDING,
            "base_port": base_port,
            "transport": transport,
            "rail_devices": list(rail_devices or DEFAULT_RAIL_DEVICES),
            "store_path": str(store_final),
            "metadata_path": str(metadata_final),
            "manifest_path": str(manifest_final),
            "daemon_socket": daemon_socket or f"/tmp/batchgen_hy4_dist_node{node_rank}.sock",
            "summary_path": summary_path or str(output_dir / f"node{node_rank}_summary.json"),
            "store_bytes": plan.store_bytes,
            "replicated_bytes": plan.replicated_bytes,
            "module_bytes": plan.module_bytes,
        }
        if store_residency is not None:
            config["store_residency"] = store_residency
            config["store_staging_dir"] = store_staging_dir or DEFAULT_STORE_STAGING_DIR

        config_tmp = staging / f"node{node_rank}.json"
        config_tmp.write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        # Validate config schema before publish.
        adapter.read_config(config_tmp)

        build_cmd = " ".join(
            shlex.quote(arg)
            for arg in [
                "python",
                "-m",
                BUILDER_MODULE,
                "--converted-ckpt",
                str(converted_ckpt.resolve()),
                "--cache-dir",
                str(cache_dir.resolve()),
                "--output-dir",
                str(output_dir),
                "--num-nodes",
                str(num_nodes),
                "--node-rank",
                str(node_rank),
                "--node-ips",
                ",".join(node_ips),
                "--transport",
                transport,
            ]
        )

        manifest = {
            "format": MANIFEST_FORMAT,
            "format_version": MANIFEST_FORMAT_VERSION,
            "builder": {"module": BUILDER_MODULE, "version": STORE_BUILDER_VERSION},
            "complete": True,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "hash_algorithm": HASH_ALGORITHM,
            "node_rank": plan.node_rank,
            "num_nodes": plan.num_nodes,
            "n_layers": plan.n_moe_layers,
            "n_experts": plan.n_experts,
            "experts_per_owner": plan.experts_per_owner,
            "store": {
                "file": adapter.store_file_name,
                "bytes": plan.store_bytes,
                "replicated_bytes": plan.replicated_bytes,
                "module_bytes": plan.module_bytes,
                "local_tensors": len(plan.local_records),
                "segment_target_bytes": SEGMENT_TARGET_BYTES,
                "segments": segment_entries,
            },
            "metadata": {
                "file": adapter.metadata_file_name,
                "bytes": len(metadata_bytes),
                "rows": len(plan.records),
                "digest": _digest_bytes(metadata_bytes),
            },
            "source": {
                "converted_ckpt": os.path.abspath(converted_ckpt),
                "fingerprint": fingerprint,
                "sidecars": plan.sidecar_count,
                "ignored_tensors": 0,
                "shards": {},
                "model_config": cfg_id,
            },
            "build_command": build_cmd,
        }
        # Validate staged rows and their segment boundaries before publishing.
        adapter.manifest_segment_spans(
            {**config, "metadata_path": str(metadata_tmp)}, manifest
        )
        manifest_tmp = staging / adapter.manifest_file_name
        manifest_tmp.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        os.replace(store_tmp, store_final)
        os.replace(metadata_tmp, metadata_final)
        os.replace(config_tmp, config_final)
        # Commit point: manifest published last.
        os.replace(manifest_tmp, manifest_final)

        # Final end-to-end verification using the server's exact preflight check.
        verify_published_distributed_weight_store(
            DistributedWeightStorePreflightRequest(
                model_name="tencent/Hy4",
                config_path=config_final,
                converted_ckpt=converted_ckpt,
                cache_dir=cache_dir,
                node_rank=node_rank,
                num_nodes=num_nodes,
            )
        )
        logger.info(
            "HY4 distributed store published for node %d/%d at %s "
            "(store=%.2f GiB, replicated=%.2f GiB, module=%.2f MiB, elapsed=%.1fs)",
            node_rank,
            num_nodes,
            config_final,
            plan.store_bytes / (1024 ** 3),
            plan.replicated_bytes / (1024 ** 3),
            plan.module_bytes / (1024 ** 2),
            time.monotonic() - t0,
        )
        return config_final
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build HY4-A49B distributed host-weight store.")
    parser.add_argument("--converted-ckpt", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-nodes", type=int, required=True)
    parser.add_argument("--node-rank", type=int, required=True)
    parser.add_argument("--node-ips", type=str, required=True)
    parser.add_argument("--daemon-socket", type=str, default=None)
    parser.add_argument("--summary-path", type=str, default=None)
    parser.add_argument("--base-port", type=int, default=DEFAULT_BASE_PORT)
    parser.add_argument("--transport", type=str, default="hierarchical_gdr", choices=WEIGHT_TRANSPORTS)
    parser.add_argument("--rail-devices", type=str, default=None)
    parser.add_argument("--store-residency", type=str, default="resident")
    parser.add_argument("--store-staging-dir", type=str, default=DEFAULT_STORE_STAGING_DIR)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ips = [ip.strip() for ip in args.node_ips.split(",") if ip.strip()]
    rails = (
        [r.strip() for r in args.rail_devices.split(",") if r.strip()]
        if args.rail_devices
        else None
    )
    residency = None if args.store_residency.lower() in ("none", "legacy", "") else args.store_residency
    build_hy4_distributed_store(
        converted_ckpt=args.converted_ckpt,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        num_nodes=args.num_nodes,
        node_rank=args.node_rank,
        node_ips=ips,
        daemon_socket=args.daemon_socket,
        summary_path=args.summary_path,
        base_port=args.base_port,
        transport=args.transport,
        rail_devices=rails,
        store_residency=residency,
        store_staging_dir=args.store_staging_dir,
        workers=args.workers,
        verify=not args.no_verify,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
