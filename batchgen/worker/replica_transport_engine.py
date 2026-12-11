"""Node replica weight transport install behind a worker seam (phase D1).

``_install_replica_transport`` owns the install of the node replica weight
transport for a prefill phase: forming the replica group from per-rank
topology records, deriving the frame layout from the installed task's module
names, and handing the core engine the plan, the cohort control block and
every member's ring segments.

The install is a function of a frozen ``ReplicaTransportContext`` built by
the worker's same-name delegator; it reads no worker attribute and writes
none. Everything the historic worker method wrote comes back in a
``ReplicaTransportInstallOutcome`` (``replica_plan_installed`` and the
member's staggered weight-copy schedule), and the delegator performs the
binds. CrossNodeTransport owns the cross-node plan and the completion thread.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        'Install replica weight transport and own the cross-node broadcast plan and completion thread.'
    ),
    "state_lifetime": "phase",
    "owned_mutable_state": (
        "CrossNodeTransport.plan",
        "CrossNodeTransport.thread",
        "CrossNodeTransport.stop_event",
        "CrossNodeTransport.replica_block_cache",
        "CrossNodeTransport.replica_plan_installed",
        "CrossNodeTransport.weight_copy_task",
    ),
    "allowed_collaborators": (
        "batchgen.native_loader",
        "batchgen.weight_replica_group",
        "batchgen.weight_replica_transport",
        "batchgen.worker.node_memory_allocator",
        "batchgen.moe.streamed_sp8_mxfp4",
    ),
    "reads": (
        "ctx.core_engine",
        "ctx.cross_node_broadcast_plan",
        "ctx.daemon_weight_source",
        "ctx.local_rank",
        "ctx.local_world_size",
        "ctx.num_prefill_module_buffer",
        "ctx.parallel_manager",
        "ctx.rank",
        "ctx.replica_block_cache",
        "ctx.shm_prefix",
        "ctx.weight_copy_fingerprint",
        "ctx.weight_copy_task",
        "ctx.weight_copy_task.values",
        "ctx.world_size",
        "engine.replica_cross_complete",
        "engine.replica_cross_frame_done",
        "engine.replica_cross_source_done",
        "manager.cross_seam_transport",
        "manager.num_experts",
    ),
    "writes": (
        "ctx.replica_block_cache[]",
    ),
    "writes_via_local": (),
    "mutates": (),
    "orderings": (
        "topology and the installed weight-copy task determine the group and frame plan before transport installation.",
        "the control block is initialized and all ranks pass the barrier before peer ring segments are exchanged and the core plan is installed.",
        "The layer enqueues each collective at its gate. Completion waits for every work handle before releasing the frame.",
    ),
}

import logging
import os
import socket
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

import torch
import torch.distributed as dist

from batchgen.native_loader import core_engine


@dataclass(frozen=True)
class ReplicaTransportContext:
    """What one transport install reads, frozen by the worker's delegator.

    Values the worker computes are resolved by the delegator and passed as
    values (``daemon_weight_source`` from the launch args,
    ``weight_copy_fingerprint`` from the worker's canonical task
    fingerprint). The context carries state objects only, never the worker
    and never a bound worker method: the node memfd identity exchange is an
    explicit call argument of the install, mirroring
    ``allocate_node_shared_tensor``'s own ``exchange`` seam.

    ``replica_block_cache`` is the worker-owned control-block memo
    (geometry key -> (tensor, memfd)); the install reads it and adds at
    most one entry in place, so a block created before a failed install
    stays cached for the next install exactly as it always did.
    """

    rank: int
    world_size: int
    local_rank: int
    local_world_size: int
    parallel_manager: Any
    daemon_weight_source: bool
    cross_node_broadcast_plan: Any
    weight_copy_task: Any
    weight_copy_fingerprint: str
    core_engine: Any
    num_prefill_module_buffer: Any
    replica_block_cache: Any
    shm_prefix: str


@dataclass(frozen=True)
class ReplicaTransportInstallOutcome:
    """What the worker must bind after one install attempt.

    ``replica_plan_installed`` is True only when the engine-side plan was
    installed; a decline returns False and the worker's flag stays what the
    preceding uninstall left it. ``staggered_weight_copy_task`` is the
    member's re-ordered schedule when the stagger changed it (the install
    already pointed the core engine's queue at it), else None — the
    ring-capacity decline can return a staggered task with no plan, which
    is exactly what the worker method left behind.
    """

    replica_plan_installed: bool
    staggered_weight_copy_task: Optional[Any] = None


def _install_replica_transport(
    ctx: ReplicaTransportContext,
    exchange: Callable[[int, int], Tuple[int, int]],
) -> ReplicaTransportInstallOutcome:
    """Install the node replica weight transport for this prefill phase.

    Forms the replica group from per-rank topology records, derives the
    frame layout from the installed task's module names, and hands the
    engine the plan, the cohort control block and every member's ring
    segments. A rank that cannot participate (no frame grammar, daemon
    or hierarchical source, no peer access, group of one) runs the
    degenerate single-member group: the uninstalled engine, which is the
    same record state machine with every record HostPrivate.
    """
    # The statements are the worker method's (repatriation R3), re-rooted on
    # the frozen context (D1): every former ``self.`` read is a ``ctx.``
    # field and the two former worker writes travel in the outcome.
    from batchgen.worker.node_memory_allocator import allocate_node_shared_tensor
    from batchgen.weight_replica_group import (
        RankRecord,
        compute_replica_groups,
        derive_frame_plan,
        derive_owner_map,
        install_record_kinds,
        stagger_task_for_member,
    )

    weight_copy_task = ctx.weight_copy_task
    staggered_task: Optional[Any] = None
    transport = getattr(
        ctx.parallel_manager, "_distributed_weight_transport", None
    )
    seam_requested = (
        getattr(ctx.parallel_manager, "cross_seam_enabled", None)
        is not None
        and ctx.parallel_manager.cross_seam_enabled()
    )
    cross_seam = (
        seam_requested
        and transport == "hierarchical_gdr"
        and ctx.cross_node_broadcast_plan is not None
    )

    def _decline(reason: str) -> None:
        if seam_requested:
            # Under the seam every member already holds the full
            # schedule, so a member without the engine binding would
            # fetch records it does not own: never run that silently.
            raise RuntimeError(
                f"Rank {ctx.rank}: cross-node replica seam requested "
                f"but the transport cannot install: {reason}"
            )
        if ctx.rank == 0:
            logging.info(
                "[REPLICA] transport not installed: %s", reason
            )

    if seam_requested and not cross_seam:
        _decline("no cross-node plan was declared for this member")
    if not dist.is_initialized():
        _decline("torch.distributed is not initialized")
        return ReplicaTransportInstallOutcome(replica_plan_installed=False)
    if ctx.daemon_weight_source and not cross_seam:
        _decline("daemon-backed weight source (spec v4, 4.1)")
        return ReplicaTransportInstallOutcome(replica_plan_installed=False)
    if transport == "hierarchical_gdr" and not cross_seam:
        _decline("hierarchical_gdr weight source (spec v4, 4.1)")
        return ReplicaTransportInstallOutcome(replica_plan_installed=False)
    plan = derive_frame_plan(weight_copy_task)
    if plan is None:
        _decline("installed task does not fit the layer grammar")
        return ReplicaTransportInstallOutcome(replica_plan_installed=False)
    # Install-step timing: the install runs once per prefill phase and
    # spans collectives, shared mappings and peer imports, so each rank
    # logs where its install time and device memory went.
    _steps: list = []
    _last = time.perf_counter()

    def _mark(step: str) -> None:
        nonlocal _last
        now = time.perf_counter()
        free_gib = torch.cuda.mem_get_info(ctx.local_rank)[0] / (1 << 30)
        _steps.append((step, now - _last, free_gib))
        _last = now

    with open("/proc/sys/kernel/random/boot_id") as handle:
        boot_id = handle.read().strip()
    record = RankRecord(
        node_identity=f"{boot_id}:{socket.gethostname()}",
        device_index=ctx.local_rank,
        peer_access_row=[
            bool(torch.cuda.can_device_access_peer(ctx.local_rank, j))
            if j != ctx.local_rank else True
            for j in range(ctx.local_world_size)
        ],
        # Canonical (order-insensitive) identity: members compare the
        # SET of modules, because a prior install staggered this
        # member's walk order and the stagger differs per member. The
        # delegator resolves the fingerprint from the worker's canonical
        # task identity before the stagger below can change the task.
        list_fingerprint=ctx.weight_copy_fingerprint,
        weight_source_kind="local",
        rank=ctx.rank,
    )
    gathered = [None] * ctx.world_size
    dist.all_gather_object(gathered, record)
    _mark("gather")
    if cross_seam:
        # Under streamed SP8 every rank of a node streams a different
        # expert shard, so no intra-node peer shares this member's
        # records; the members that do share them live on other nodes
        # and cannot share memory. The engine therefore runs a
        # single-member group: routed experts take their cross-node
        # kind (source root: owned; others: CrossReplica, landed by the
        # comm thread), every other record is this rank's own host copy.
        group = [ctx.rank]
        owners = {
            name: ctx.rank
            for names in weight_copy_task.values()
            for name in names
        }
        kinds = {name: "HostPrivate" for name in owners}
        for name, kind in ctx.cross_node_broadcast_plan.kinds.items():
            if name not in kinds:
                raise RuntimeError(
                    f"Rank {ctx.rank}: cross-node plan names {name}, "
                    "which is not in the installed task"
                )
            # The source root owns every record of its slot; with no
            # intra peers a shared record has no reader but itself.
            kinds[name] = (
                "CrossReplica" if kind == "CrossReplica" else "HostShared"
            )
    else:
        groups = compute_replica_groups({r.rank: r for r in gathered})
        group = sorted(groups[ctx.rank])
        if len(group) < 2:
            _decline("replica group has one member")
            return ReplicaTransportInstallOutcome(
                replica_plan_installed=False
            )
        owners = derive_owner_map(group, weight_copy_task, plan)
        kinds = install_record_kinds(ctx.rank, group, owners)
    member_index = group.index(ctx.rank)
    # Ring capacity is checked BEFORE the stagger publishes a reordered
    # queue to the core engine: a decline after set_weight_copy_queue
    # leaves the producer walking the staggered order while the model
    # keeps its single-member canonical consumption, and the two
    # deadlock until the 300 s stall (HY4 e12, 2026-12-03). A declined
    # install must leave the engine queue exactly as the phase instance
    # built it.
    for _module_type in sorted(weight_copy_task):
        if not weight_copy_task[_module_type]:
            continue
        _ring_slots = int(ctx.num_prefill_module_buffer[_module_type])
        if (
            not cross_seam or _module_type == "routed_expert"
        ) and _ring_slots < 2 * plan.frame_size[_module_type]:
            _decline(
                f"ring capacity for {_module_type} is {_ring_slots} "
                f"slots, the two-frame rendezvous needs "
                f"{2 * plan.frame_size[_module_type]}"
            )
            return ReplicaTransportInstallOutcome(
                replica_plan_installed=False
            )
    # Stagger this member's within-layer walk (own block first, then
    # the other owners round-robin) and rebuild the engine queue to
    # match; the producer has not started. Record identity stays
    # canonical by name, so barriers are unaffected. A single-member
    # group has no other owner to stagger against.
    if len(group) > 1:
        staggered = stagger_task_for_member(
            weight_copy_task, plan, owners, group, ctx.rank
        )
        if staggered != weight_copy_task:
            weight_copy_task = staggered
            staggered_task = staggered
            ctx.core_engine.set_weight_copy_queue(staggered)
    layers_per_pass = len(plan.layer_sequence)
    # Record indices: one frame's records in (sorted type, in-frame
    # position) order, identical on every member.
    type_offsets = {}
    offset = 0
    for module_type in sorted(plan.frame_size):
        type_offsets[module_type] = offset
        offset += plan.frame_size[module_type]
    records_per_frame = offset
    num_types = len(type_offsets)
    from batchgen.weight_replica_transport import in_frame_positions

    # Record index = the record's position among its type's records in
    # its frame (canonical order), never the raw expert id: a streamed
    # SP8 slot holds a block of global expert ids, while the per-frame
    # record table is sized by the frame's record count.
    positions = in_frame_positions(weight_copy_task, plan)
    modules = []
    for module_type in sorted(weight_copy_task):
        names = weight_copy_task[module_type]
        if not names:
            continue
        # Ring capacity was verified before the stagger was published;
        # only records that peers read need the two-frame rendezvous
        # (under the seam that is the routed experts alone).
        for name in names:
            layer_position, _expert = plan.position[name]
            record_index = type_offsets[module_type] + positions[name]
            owner_member = group.index(owners[name])
            kind = {
                "HostShared": 0,
                "HostPrivate": 1,
                "Replica": 2,
                "CrossReplica": 3,
            }[kinds[name]]
            modules.append(
                (
                    module_type,
                    name,
                    kind,
                    owner_member,
                    layer_position,
                    record_index,
                )
            )
    _mark("plan")
    # The control block: one shared node mapping per geometry, reused
    # across installs of the same shape. Barrier words are per
    # (member, type): frame completion is monotone only within a type.
    key = (len(group), records_per_frame, num_types)
    cached = ctx.replica_block_cache.get(key)
    if cached is None and cross_seam:
        # A single-member group shares the block with nobody: a
        # process-private mapping replaces the node-shared one, whose
        # creator handshake assumes every node rank joins one group.
        nbytes = int(
            core_engine.replica_control_block_bytes(
                len(group), records_per_frame, num_types
            )
        )
        # The block's header is cache-line aligned (alignas(64)) and the
        # CPU allocator does not promise that alignment, so carve an
        # aligned window out of a slightly larger buffer; the slice keeps
        # the backing storage alive.
        backing = torch.zeros(nbytes + 64, dtype=torch.uint8)
        start = (-backing.data_ptr()) % 64
        cached = (backing[start:start + nbytes], None)
        ctx.replica_block_cache[key] = cached
    if cached is None:
        nbytes = int(
            core_engine.replica_control_block_bytes(
                len(group), records_per_frame, num_types
            )
        )
        storage, memfd = allocate_node_shared_tensor(
            label=(
                f"{ctx.shm_prefix}replica_block_"
                f"{len(group)}x{records_per_frame}x{num_types}"
            ),
            rows=nbytes,
            width=1,
            dtype=torch.uint8,
            is_creator=ctx.local_rank == 0,
            exchange=exchange,
            barrier=dist.barrier,
        )
        cached = (storage.view(-1), memfd)
        ctx.replica_block_cache[key] = cached
    block_tensor = cached[0]
    if member_index == 0:
        core_engine.replica_control_block_initialize(
            block_tensor, len(group), records_per_frame, num_types
        )
    dist.barrier()
    _mark("block")
    # Ring segments travel as exported VMM fds over a node-local unix
    # socket (SCM_RIGHTS): the peer maps only the segment, so the import
    # is milliseconds and leaves no foreign context or whole-device peer
    # mapping behind (the torch CUDA-IPC path cost minutes and GiBs on a
    # serving worker; slice 2c). The /proc/<pid>/fd reopen seam does not
    # work for driver fds (VMM P1, finding C1), so the fds are sent.
    import socket as _socket

    types = sorted(plan.frame_size)
    own_fds = {}
    own_bytes = {}
    field_layouts = {}
    for module_type in types:
        fd, mapped = ctx.core_engine.ring_segment_export_fd(module_type)
        own_fds[module_type] = int(fd)
        own_bytes[module_type] = int(mapped)
        field_layouts[module_type] = [
            (int(offset), int(stride), int(nbytes))
            for offset, stride, nbytes in
            ctx.core_engine.ring_field_layout(module_type)
        ]
    _mark("export")
    peer_fds = {t: [-1] * len(group) for t in types}
    peer_bytes = {t: [0] * len(group) for t in types}
    for module_type in types:
        peer_bytes[module_type][member_index] = own_bytes[module_type]
    listener = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
    sock_name = (
        f"\0{ctx.shm_prefix}replica-fd-{ctx.rank}"
    )
    try:
        listener.bind(sock_name)
        listener.listen(len(group))
        dist.barrier()
        payload = repr(
            (ctx.rank, types, [own_bytes[t] for t in types])
        ).encode()
        senders = []
        for member_rank in group:
            if member_rank == ctx.rank:
                continue
            peer = _socket.socket(
                _socket.AF_UNIX, _socket.SOCK_STREAM
            )
            peer.connect(
                f"\0{ctx.shm_prefix}replica-fd-"
                f"{member_rank}"
            )
            _socket.send_fds(
                peer, [payload], [own_fds[t] for t in types]
            )
            senders.append(peer)
        for _ in range(len(group) - 1):
            conn, _addr = listener.accept()
            with conn:
                data, fds, _flags, _addr2 = _socket.recv_fds(
                    conn, 4096, len(types)
                )
                import ast as _ast

                sender_rank, sender_types, sender_bytes = (
                    _ast.literal_eval(data.decode())
                )
                if sender_types != types or len(fds) != len(types):
                    raise RuntimeError(
                        f"Rank {ctx.rank}: replica fd exchange from "
                        f"rank {sender_rank} carried types "
                        f"{sender_types} ({len(fds)} fds), expected "
                        f"{types}"
                    )
                sender_member = group.index(sender_rank)
                for module_type, fd, nbytes in zip(
                    types, fds, sender_bytes
                ):
                    peer_fds[module_type][sender_member] = int(fd)
                    peer_bytes[module_type][sender_member] = int(nbytes)
        # The senders may close only after every receiver imported.
        dist.barrier()
        for peer in senders:
            peer.close()
    finally:
        listener.close()
    _mark("handles")
    try:
        ctx.core_engine.install_replica_plan(
            member_index,
            len(group),
            layers_per_pass,
            records_per_frame,
            modules,
            block_tensor,
            peer_fds,
            peer_bytes,
            field_layouts,
        )
    finally:
        for module_type in types:
            os.close(own_fds[module_type])
            for fd in peer_fds[module_type]:
                if fd >= 0:
                    os.close(fd)
    _mark("engine")
    logging.info(
        "[REPLICA] install steps rank=%d: %s",
        ctx.rank,
        " ".join(
            f"{n}={d:.2f}s/free={f:.1f}G" for n, d, f in _steps
        ),
    )
    if ctx.rank == group[0]:
        logging.info(
            "[REPLICA] installed: group=%s member=%d records/frame=%d "
            "layers/pass=%d fingerprint=%s",
            group,
            member_index,
            records_per_frame,
            layers_per_pass,
            record.list_fingerprint[:16],
        )
    return ReplicaTransportInstallOutcome(
        replica_plan_installed=True,
        staggered_weight_copy_task=staggered_task,
    )


class CrossNodeTransport:
    """Own the installed broadcast plan, replica transport state, and completion thread."""

    def __init__(self):
        self.plan = None
        self.stop_event = None
        self.thread = None
        self.replica_block_cache: dict = {}
        self.replica_plan_installed: bool = False
        self.weight_copy_task: Optional[dict] = None

    def set_replica_plan_installed(self, installed: bool) -> None:
        """Record whether the node replica weight transport plan is installed."""
        self.replica_plan_installed = bool(installed)

    def set_weight_copy_task(self, task: Optional[dict]) -> None:
        """Bind the active phase's weight-copy task schedule."""
        self.weight_copy_task = task

    def set_replica_block_cache(self, cache: dict) -> None:
        """Replace the geometry-keyed replica control-block cache."""
        self.replica_block_cache = dict(cache)

    def cache_replica_block(self, key: Any, entry: Any) -> None:
        """Store one geometry-keyed replica control-block entry."""
        self.replica_block_cache[key] = entry

    def clear_replica_block_cache(self) -> None:
        """Drop all cached replica control-block entries."""
        self.replica_block_cache.clear()

    def install_plan(self, manager, task, rank, world_size, local_rank, local_world_size):
        """Derive the broadcast plan for a streamed hierarchical member."""
        self.plan = None
        transport = getattr(
            manager, "_distributed_weight_transport", None
        )
        if transport != "hierarchical_gdr":
            return
        if world_size % local_world_size:
            logging.info(
                "[XREPLICA] no cross-node plan: world %d is not a whole "
                "number of %d-rank nodes", world_size,
                local_world_size,
            )
            return
        num_nodes = world_size // local_world_size
        if num_nodes < 2:
            return
        from batchgen.weight_replica_transport import build_cross_node_plan

        try:
            plan = build_cross_node_plan(
                task,
                num_nodes=num_nodes,
                local_world=local_world_size,
                rank=rank,
                num_experts=int(manager.num_experts),
            )
        except ValueError as error:
            raise RuntimeError(
                "hierarchical_gdr requires a cross-node seam plan; "
                f"derivation failed: {error}"
            ) from error
        self.plan = plan
        if rank == plan.group.source_root or local_rank == 0:
            logging.info(
                "[XREPLICA] cross-node plan: slot=%d group=%s source_root=%d "
                "frames=%d cross_records=%d",
                plan.group.local_slot, list(plan.group.ranks),
                plan.group.source_root, len(plan.broadcast.frames),
                sum(1 for kind in plan.kinds.values()
                    if kind == "CrossReplica"),
            )

    def start(self, manager, task, engine, rank, local_rank):
        """Launch collectives at the layer gate and reap completed frames on a thread."""
        import queue as _queue

        from batchgen.moe.streamed_sp8_mxfp4 import StreamedSP8LayerBuffer
        from batchgen.weight_replica_group import derive_frame_plan

        plan = self.plan
        group, root, is_source = manager.cross_seam_transport()
        frame_plan = derive_frame_plan(task)
        if plan is None or group is None or frame_plan is None:
            raise RuntimeError(
                "seam broadcaster needs a declared plan, a cross group and a "
                "frame plan"
            )
        layer_position = {
            int(layer): position
            for position, layer in enumerate(frame_plan.layer_sequence)
        }
        layers_per_pass = len(frame_plan.layer_sequence)
        expected = {
            frame.frame % layers_per_pass: len(frame.records)
            for frame in plan.broadcast.frames
        }
        comm_stream = torch.cuda.Stream(device=local_rank)
        done = _queue.Queue()
        stop_event = threading.Event()

        last_flat = None

        class _SeamBroadcaster:
            """Issue one frame's cross-node collective at the layer's gate."""

            @staticmethod
            def enqueue(layer_idx: int) -> None:
                nonlocal last_flat
                position = layer_position.get(int(layer_idx))
                if position is None or position not in expected:
                    raise RuntimeError(
                        f"Rank {rank}: layer {layer_idx} has no cross-node frame"
                    )
                flat = position
                if last_flat is not None:
                    step = position - last_flat % layers_per_pass
                    if step <= 0:
                        step += layers_per_pass
                    flat = last_flat + step
                want = expected[position]
                staged = engine.replica_cross_wait_staged(
                    flat, want, int(PREFETCH_TIMEOUT_MS)
                )
                if len(staged) < want:
                    raise RuntimeError(
                        f"Rank {rank}: frame {flat} (layer {layer_idx}) staged "
                        f"{len(staged)}/{want} records before the launch timeout"
                    )
                staged = sorted(staged)
                # The collective runs on the process group's own internal
                # stream; an event recorded on the ambient stream completes
                # immediately and does NOT cover the NCCL work, so completion
                # is tracked through the Work handles the group returns.
                # One NCCL group per frame: the frame's records x tensors are
                # issued as a single coalesced launch. Issued one by one, these
                # per-record messages serialize on the stream and stay far
                # below large-message RDMA bandwidth, so receivers stall on
                # ring landings. The whole frame is ring-resident (two frames
                # of slots), so completing it as one unit cannot starve the
                # producer.
                records = []
                with torch.cuda.stream(comm_stream):
                    with dist._coalescing_manager(
                        group=group, device=comm_stream.device, async_ops=True,
                    ) as coalesced:
                        for _index, mtype, mname, _source in staged:
                            # Resolve by the record's (frame, index) key: a
                            # (type, name) scan can land on another in-flight
                            # frame's slot (name recurs across passes).
                            views = engine.replica_cross_slot_views(flat, _index)
                            for tensor_name in sorted(views):
                                dist.broadcast(
                                    views[tensor_name], root,
                                    group=group, async_op=True,
                                )
                            records.append(_index)
                last_flat = flat
                done.put((flat, list(coalesced.works), records))

        PREFETCH_TIMEOUT_MS = 300_000

        def _complete() -> None:
            while not stop_event.is_set():
                try:
                    flat, works, records = done.get(timeout=1.0)
                except _queue.Empty:
                    continue
                try:
                    # The frame's coalesced group completes as one unit; every
                    # record is then released (source) or reported landed
                    # (receiver) through the same per-record seam calls.
                    for work in works:
                        while not work.is_completed():
                            if stop_event.is_set():
                                return
                            time.sleep(0.001)
                    for record_index in records:
                        if is_source:
                            engine.replica_cross_source_done(
                                flat, record_index
                            )
                        else:
                            engine.replica_cross_complete(flat, record_index)
                    engine.replica_cross_frame_done(flat)
                except RuntimeError as error:
                    if stop_event.is_set():
                        return
                    logging.error(
                        "[XREPLICA] rank %d completion of frame %d failed: %s",
                        rank, flat, error,
                    )
                    return

        StreamedSP8LayerBuffer.seam_broadcaster = _SeamBroadcaster()
        thread = threading.Thread(
            target=_complete, name="xreplica-complete", daemon=True
        )
        thread.start()
        self.stop_event = stop_event
        self.thread = thread
        if is_source or local_rank == 0:
            logging.info(
                "[XREPLICA] seam broadcaster bound: source=%s root=%d "
                "frames/pass=%d (launch at the layer gate)",
                is_source, root, len(expected),
            )

    def stop(self) -> None:
        from batchgen.moe.streamed_sp8_mxfp4 import StreamedSP8LayerBuffer

        StreamedSP8LayerBuffer.seam_broadcaster = None
        stop_event = self.stop_event
        thread = self.thread
        if stop_event is None or thread is None:
            return
        stop_event.set()
        thread.join(timeout=10.0)
        if thread.is_alive():
            logging.warning(
                "[XREPLICA] comm thread did not stop within 10 s"
            )
        self.stop_event = None
        self.thread = None
