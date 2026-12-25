"""Validation and lifetime ownership for launcher-transferred lane leases."""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": 'Validation and lifetime ownership of launcher-transferred GPU lane leases.',
    "state_lifetime": 'process',
    "owned_mutable_state": (
        "LaneLease._manifest_fd",
        "LaneLease._resource_fds",
    ),
    "allowed_collaborators": (
        "batchgen.hardware.numa",
    ),
}

import fcntl
import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

import batchgen.hardware.numa as numa


LANE_LOCK_ROOT = Path("/tmp/batchgen-lane-leases")
_CACHE_ENV_PATHS = {
    "temp": "TMPDIR",
    "torch_extensions": "TORCH_EXTENSIONS_DIR",
    "triton": "TRITON_CACHE_DIR",
    "torchinductor": "TORCHINDUCTOR_CACHE_DIR",
    "cuda": "CUDA_CACHE_PATH",
    "flashinfer": "FLASHINFER_WORKSPACE_DIR",
    "dg_jit": "DG_JIT_CACHE_DIR",
    "xdg": "XDG_CACHE_HOME",
}


class LaneLeaseError(RuntimeError):
    """Raised when a shared runtime's inherited lease bundle is invalid."""


def read_lane_manifest(manifest_fd: int) -> dict:
    """Read the inherited manifest without consuming or taking over its FD."""

    if type(manifest_fd) is not int or manifest_fd < 0:
        raise LaneLeaseError("shared runtime requires --lane-lease-manifest-fd")
    try:
        metadata = os.fstat(manifest_fd)
    except OSError as exc:
        raise LaneLeaseError("lane lease manifest FD is not open") from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise LaneLeaseError("lane lease manifest FD must be a regular file")
    if metadata.st_uid != os.geteuid():
        raise LaneLeaseError("lane lease manifest is not owned by this user")
    if not 0 < metadata.st_size <= 64 * 1024:
        raise LaneLeaseError("lane lease manifest has an invalid size")
    try:
        payload = os.pread(manifest_fd, metadata.st_size, 0)
        manifest = json.loads(payload.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LaneLeaseError("lane lease manifest is not valid JSON") from exc
    if not isinstance(manifest, dict):
        raise LaneLeaseError("lane lease manifest must be a JSON object")
    return manifest


def read_lane_memory_budget(manifest: dict) -> tuple[tuple[int, ...], int]:
    """Validate the same memory fields at preflight and lease acquisition."""

    version = manifest.get("version")
    if type(version) is not int or version != 2:
        raise LaneLeaseError("unsupported lane lease manifest version (expected 2)")
    nodes = _integer_list(manifest, "numa_nodes")
    reservation = manifest.get("host_memory_reservation_bytes")
    if type(reservation) is not int or reservation <= 0:
        raise LaneLeaseError("lane lease has invalid host_memory_reservation_bytes")
    return tuple(sorted(nodes)), reservation


def _canonical_path(value: os.PathLike[str] | str) -> str:
    return str(Path(value).expanduser().resolve())


def _resource_filename(resource: str) -> str:
    digest = hashlib.sha256(resource.encode("utf-8")).hexdigest()
    return f"{digest}.lock"


def _expected_paths(args: Any) -> dict[str, str]:
    if not args.log_dir:
        raise LaneLeaseError("shared runtime requires explicit --log-dir")
    paths = {
        "logs": _canonical_path(args.log_dir),
        "storage": _canonical_path(args.storage_path),
        "converted_checkpoint": _canonical_path(args.converted_ckpt_dir),
    }
    for name, env_name in _CACHE_ENV_PATHS.items():
        value = os.environ.get(env_name)
        if not value:
            raise LaneLeaseError(
                f"shared runtime requires explicit {env_name}"
            )
        paths[name] = _canonical_path(value)
    return paths


def _expected_resources(
    *,
    gpu_uuids: list[str],
    listen_port: int,
    dist_init_ports: list[int],
    pynccl_port_base: int,
    pynccl_port_span: int,
    world_size: int,
    paths: dict[str, str],
) -> set[str]:
    resources = {f"gpu:{uuid}" for uuid in gpu_uuids}
    resources.add(f"port:{listen_port}")
    resources.update(f"port:{port}" for port in dist_init_ports)
    if world_size > 1:
        resources.add(f"pynccl:{pynccl_port_base}:{pynccl_port_span}")
    resources.update(
        f"path:{hashlib.sha256(path.encode('utf-8')).hexdigest()}"
        for path in paths.values()
    )
    return resources


def _integer_list(manifest: dict[str, Any], field: str) -> list[int]:
    values = manifest.get(field)
    if (
        not isinstance(values, list)
        or not values
        or any(type(value) is not int or value < 0 for value in values)
        or len(set(values)) != len(values)
    ):
        raise LaneLeaseError(f"invalid lane lease {field}")
    return values


class LaneLease:
    """Own inherited GPU, port, and writable-path lock descriptors."""

    def __init__(
        self, manifest_fd: int, resource_fds: list[int], manifest: dict[str, Any]
    ) -> None:
        self.numa_nodes = tuple(sorted(manifest["numa_nodes"]))
        self.host_memory_reservation_bytes = manifest["host_memory_reservation_bytes"]
        self.allowed_cpus = tuple(sorted(manifest["allowed_cpus"]))
        self.allow_cross_numa = manifest["allow_cross_numa"]
        self.dist_init_ports = tuple(manifest["dist_init_ports"])
        self._manifest_fd = manifest_fd
        self._resource_fds = resource_fds

    @classmethod
    def acquire(
        cls,
        args: Any,
        *,
        lock_root: Path = LANE_LOCK_ROOT,
    ) -> "LaneLease":
        manifest_fd = args.lane_lease_manifest_fd
        if type(manifest_fd) is not int or manifest_fd < 0:
            raise LaneLeaseError(
                "shared runtime requires --lane-lease-manifest-fd"
            )
        resource_fds: list[int] = []
        try:
            manifest = read_lane_manifest(manifest_fd)
            nodes, _ = read_lane_memory_budget(manifest)
            resource_fds = cls._validate_manifest(
                args,
                manifest,
                nodes=nodes,
                manifest_fd=manifest_fd,
                lock_root=lock_root,
            )
            try:
                for fd in resource_fds:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    os.set_inheritable(fd, False)
                os.set_inheritable(manifest_fd, False)
                # WorkerManager acquires here before resolving placement for
                # every server-owned allocation on this same thread.
                lease = cls(manifest_fd, resource_fds, manifest)
                numa.bind_process_or_thread_to_numa(lease.numa_nodes)
                if numa.resolve_effective_numa_nodes() != lease.numa_nodes:
                    raise LaneLeaseError("effective NUMA nodes differ from lane lease")
                if set(os.sched_getaffinity(0)) != set(lease.allowed_cpus):
                    raise LaneLeaseError("effective CPU affinity differs from allowed_cpus")
            except BaseException:
                for fd in reversed(resource_fds):
                    cls._close_fd(fd)
                raise
            return lease
        except BaseException:
            cls._close_fd(manifest_fd)
            raise

    @classmethod
    def _validate_manifest(
        cls,
        args: Any,
        manifest: dict[str, Any],
        *,
        nodes: tuple[int, ...],
        manifest_fd: int,
        lock_root: Path,
    ) -> list[int]:
        if manifest.get("instance_id") != args.instance_id:
            raise LaneLeaseError("lane lease instance_id does not match server")

        gpu_uuids = manifest.get("gpu_uuids")
        if not isinstance(gpu_uuids, list) or not gpu_uuids:
            raise LaneLeaseError("lane lease gpu_uuids must be a non-empty list")
        if any(
            not isinstance(uuid, str) or not uuid.startswith("GPU-")
            for uuid in gpu_uuids
        ):
            raise LaneLeaseError("lane lease contains an invalid GPU UUID")
        visible = tuple(
            item.strip()
            for item in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
            if item.strip()
        )
        if tuple(gpu_uuids) != visible:
            raise LaneLeaseError(
                "lane lease GPU UUID order must equal CUDA_VISIBLE_DEVICES"
            )
        if len(gpu_uuids) != args.world_size:
            raise LaneLeaseError("lane lease GPU count must equal world_size")

        if len(set(gpu_uuids)) != len(gpu_uuids):
            raise LaneLeaseError("lane lease contains duplicate GPU UUIDs")
        cross = manifest.get("allow_cross_numa")
        if type(cross) is not bool:
            raise LaneLeaseError("invalid lane lease allow_cross_numa")
        if len(nodes) > 1 and not cross:
            raise LaneLeaseError("split NUMA lane requires --allow-cross-numa")
        mapping = numa.gpu_numa_nodes(gpu_uuids)
        if set(mapping) != set(gpu_uuids) or set(mapping.values()) != set(nodes):
            raise LaneLeaseError("lane lease numa_nodes do not match GPU affinity")
        if not set(nodes).issubset(numa.resolve_effective_numa_nodes()):
            raise LaneLeaseError("lane lease numa_nodes outside inherited placement")
        node_cpus = {cpu for node in nodes for cpu in numa.node_cpulist(node)}
        cpus = _integer_list(manifest, "allowed_cpus")
        if set(cpus) != node_cpus.intersection(os.sched_getaffinity(0)):
            raise LaneLeaseError("lane lease allowed_cpus do not match NUMA affinity")

        _, dist_port = args.dist_init_addr.rsplit(":", 1)
        islands = manifest.get("num_islands")
        decode_ep = getattr(args, "decode_moe_ep", None)
        if (
            type(islands) is not int
            or not 1 <= islands <= args.world_size
            or args.world_size % islands
            or islands != getattr(args, "num_islands", islands)
            or (decode_ep is not None and decode_ep * islands != args.world_size)
        ):
            raise LaneLeaseError("invalid lane lease num_islands")
        ports = _integer_list(manifest, "dist_init_ports")
        pynccl = range(args.pynccl_port_base, args.pynccl_port_base + args.pynccl_port_span)
        if (
            ports != list(range(int(dist_port), int(dist_port) + islands))
            or ports[0] < 1
            or ports[-1] > 65535
            or args.listen_port in ports
            or (args.world_size > 1 and any(port in pynccl for port in ports))
        ):
            raise LaneLeaseError("lane lease dist_init_ports do not match server")
        expected_scalars = {
            "listen_port": args.listen_port,
            "dist_init_port": int(dist_port),
            "pynccl_port_base": args.pynccl_port_base,
            "pynccl_port_span": args.pynccl_port_span,
        }
        for name, expected in expected_scalars.items():
            if type(manifest.get(name)) is not int or manifest[name] != expected:
                raise LaneLeaseError(f"lane lease {name} does not match server")

        paths = _expected_paths(args)
        if manifest.get("paths") != paths:
            raise LaneLeaseError("lane lease writable paths do not match server")
        expected_resources = _expected_resources(
            gpu_uuids=gpu_uuids,
            listen_port=args.listen_port,
            dist_init_ports=ports,
            pynccl_port_base=args.pynccl_port_base,
            pynccl_port_span=args.pynccl_port_span,
            world_size=args.world_size,
            paths=paths,
        )
        resources = manifest.get("resources")
        if not isinstance(resources, dict) or set(resources) != expected_resources:
            raise LaneLeaseError("lane lease resource set does not match server")

        if lock_root.is_symlink() or not lock_root.is_dir():
            raise LaneLeaseError("lane lease lock root is not a directory")
        root_metadata = lock_root.stat()
        if root_metadata.st_uid != os.geteuid() or root_metadata.st_mode & 0o077:
            raise LaneLeaseError("lane lease lock root ownership or mode is unsafe")
        resolved_root = lock_root.resolve()
        resource_fds: list[int] = []
        for resource in sorted(expected_resources):
            fd = resources[resource]
            if type(fd) is not int or fd < 0 or fd == manifest_fd:
                raise LaneLeaseError(f"invalid descriptor for {resource}")
            if fd in resource_fds:
                raise LaneLeaseError("lane lease resource descriptors must be unique")
            try:
                metadata = os.fstat(fd)
                expected = (resolved_root / _resource_filename(resource)).lstat()
            except OSError as exc:
                raise LaneLeaseError(
                    f"lane lease descriptor for {resource} is not open"
                ) from exc
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
                or not os.path.samestat(metadata, expected)
            ):
                raise LaneLeaseError(
                    f"lane lease descriptor target does not match {resource}"
                )
            resource_fds.append(fd)
        return resource_fds

    @staticmethod
    def _close_fd(fd: int) -> None:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass

    def close(self) -> None:
        for fd in reversed(self._resource_fds):
            self._close_fd(fd)
        self._resource_fds.clear()
        self._close_fd(self._manifest_fd)
        self._manifest_fd = -1
