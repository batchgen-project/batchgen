"""Node replica weight transport install and cross-node broadcast owner.

Responsibility: Install replica weight transport and coordinate cross-node broadcasts.
Owns: The broadcast plan, completion thread, stop event, block cache and copy task reference.
Depends on: Replica groups, native transport, shared memory and distributed collectives.
Out of scope: Choosing the model layout or executing expert computation.

``CrossNodeTransport`` owns the cross-node broadcast plan, completion thread,
and the node replica weight transport state (``replica_block_cache``,
``replica_plan_installed``, ``weight_copy_task``). ``install_replica_transport``
and ``uninstall_replica_transport`` operate directly on ``self`` with explicit
non-worker inputs, mutating owned transport state in place.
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
        "batchgen.runtime.native_loader",
        "batchgen.distributed.weight_replica_group",
        "batchgen.distributed.weight_replica_transport",
        "batchgen.worker.node_memory_allocator",
        "batchgen.ops.moe.stream_transport",
    ),
    "reads": (
        "engine.install_replica_plan",
        "engine.replica_cross_complete",
        "engine.replica_cross_frame_done",
        "engine.replica_cross_source_done",
        "engine.ring_field_layout",
        "engine.ring_segment_export_fd",
        "engine.set_weight_copy_queue",
        "engine.uninstall_replica_plan",
        "engine.weight_stream_status",
        "manager.cross_seam_transport",
        "manager.num_experts",
        "parallel_manager.cross_seam_enabled",
    ),
    "writes": (),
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
from typing import Any, Callable, Optional, Tuple

import torch
import torch.distributed as dist

from batchgen.runtime.native_loader import core_engine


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

    def uninstall_replica_transport(
        self, *, engine: Any, rank: int, streamed_sp8_h2d_installed: bool = False
    ) -> None:
        """Tear the replica plan down in the spec v4 order (4.5).

        The producer is already stopped by every caller. The group barrier
        orders every member's last pull before any member drops its imports
        or rebuilds its ring; a group of one passes it trivially.
        """
        if not self.replica_plan_installed:
            return
        if self.thread is not None:
            self.stop()
        # The phase's transport counters, before they are lost with the plan.
        # Zero replica_pulled with a plan installed means the pull path never
        # ran — that is a finding, never a pass.
        status = engine.weight_stream_status()
        by_type = {
            module_type: {
                "copied": entry.get("copied", 0),
                "replica_pulled": entry.get("replica_pulled", 0),
            }
            for module_type, entry in status.get("by_type", {}).items()
        }
        logging.info(
            "[REPLICA] uninstall rank=%d counters=%s producer_seconds=%s",
            rank,
            by_type,
            status.get("producer_seconds"),
        )
        dist.barrier()
        engine.uninstall_replica_plan()
        # Peer imports retain physical pages until the last rank uninstalls.
        if streamed_sp8_h2d_installed:
            dist.barrier()
        self.replica_plan_installed = False

    def install_replica_transport(
        self,
        *,
        rank: int,
        world_size: int,
        local_rank: int,
        local_world_size: int,
        parallel_manager: Any,
        daemon_weight_source: bool,
        weight_copy_fingerprint: str,
        engine: Any,
        num_prefill_module_buffer: Any,
        shm_prefix: str,
        exchange: Callable[[int, int], Tuple[int, int]],
    ) -> bool:
        """Install the node replica weight transport for this prefill phase.

        Forms the replica group from per-rank topology records, derives the
        frame layout from the installed task's module names, and hands the
        engine the plan, the cohort control block and every member's ring
        segments. A rank that cannot participate (no frame grammar, daemon
        or hierarchical source, no peer access, group of one) runs the
        degenerate single-member group: the uninstalled engine, which is the
        same record state machine with every record HostPrivate.
        """
        from batchgen.worker.node_memory_allocator import allocate_node_shared_tensor
        from batchgen.distributed.weight_replica_group import (
            RankRecord,
            compute_replica_groups,
            derive_frame_plan,
            derive_owner_map,
            install_record_kinds,
            stagger_task_for_member,
        )

        weight_copy_task = self.weight_copy_task
        transport = getattr(
            parallel_manager, "_distributed_weight_transport", None
        )
        seam_requested = (
            getattr(parallel_manager, "cross_seam_enabled", None)
            is not None
            and parallel_manager.cross_seam_enabled()
        )
        cross_seam = (
            seam_requested
            and transport == "hierarchical_gdr"
            and self.plan is not None
        )

        def _decline(reason: str) -> None:
            if seam_requested:
                # Under the seam every member already holds the full
                # schedule, so a member without the engine binding would
                # fetch records it does not own: never run that silently.
                raise RuntimeError(
                    f"Rank {rank}: cross-node replica seam requested "
                    f"but the transport cannot install: {reason}"
                )
            if rank == 0:
                logging.info(
                    "[REPLICA] transport not installed: %s", reason
                )

        if seam_requested and not cross_seam:
            _decline("no cross-node plan was declared for this member")
        if not dist.is_initialized():
            _decline("torch.distributed is not initialized")
            return False
        if daemon_weight_source and not cross_seam:
            _decline("daemon-backed weight source (spec v4, 4.1)")
            return False
        if transport == "hierarchical_gdr" and not cross_seam:
            _decline("hierarchical_gdr weight source (spec v4, 4.1)")
            return False
        plan = derive_frame_plan(weight_copy_task)
        if plan is None:
            _decline("installed task does not fit the layer grammar")
            return False
        # Install-step timing: the install runs once per prefill phase and
        # spans collectives, shared mappings and peer imports, so each rank
        # logs where its install time and device memory went.
        _steps: list = []
        _last = time.perf_counter()

        def _mark(step: str) -> None:
            nonlocal _last
            now = time.perf_counter()
            free_gib = torch.cuda.mem_get_info(local_rank)[0] / (1 << 30)
            _steps.append((step, now - _last, free_gib))
            _last = now

        with open("/proc/sys/kernel/random/boot_id") as handle:
            boot_id = handle.read().strip()
        record = RankRecord(
            node_identity=f"{boot_id}:{socket.gethostname()}",
            device_index=local_rank,
            peer_access_row=[
                bool(torch.cuda.can_device_access_peer(local_rank, j))
                if j != local_rank else True
                for j in range(local_world_size)
            ],
            # Canonical (order-insensitive) identity: members compare the
            # SET of modules, because a prior install staggered this
            # member's walk order and the stagger differs per member. The
            # caller resolves the fingerprint from the canonical task identity
            # before the stagger below can change the task.
            list_fingerprint=weight_copy_fingerprint,
            weight_source_kind="local",
            rank=rank,
        )
        gathered = [None] * world_size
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
            group = [rank]
            owners = {
                name: rank
                for names in weight_copy_task.values()
                for name in names
            }
            kinds = {name: "HostPrivate" for name in owners}
            for name, kind in self.plan.kinds.items():
                if name not in kinds:
                    raise RuntimeError(
                        f"Rank {rank}: cross-node plan names {name}, "
                        "which is not in the installed task"
                    )
                # The source root owns every record of its slot; with no
                # intra peers a shared record has no reader but itself.
                kinds[name] = (
                    "CrossReplica" if kind == "CrossReplica" else "HostShared"
                )
        else:
            groups = compute_replica_groups({r.rank: r for r in gathered})
            group = sorted(groups[rank])
            if len(group) < 2:
                _decline("replica group has one member")
                return False
            owners = derive_owner_map(group, weight_copy_task, plan)
            kinds = install_record_kinds(rank, group, owners)
        member_index = group.index(rank)
        # Ring capacity is checked BEFORE the stagger publishes a reordered
        # queue to the core engine: a decline after set_weight_copy_queue
        # leaves the producer walking the staggered order while the model
        # keeps its single-member canonical consumption, and the two
        # deadlock until the 300 s stall. A declined install must leave the
        # engine queue exactly as the phase instance built it.
        for _module_type in sorted(weight_copy_task):
            if not weight_copy_task[_module_type]:
                continue
            _ring_slots = int(num_prefill_module_buffer[_module_type])
            if (
                not cross_seam or _module_type == "routed_expert"
            ) and _ring_slots < 2 * plan.frame_size[_module_type]:
                _decline(
                    f"ring capacity for {_module_type} is {_ring_slots} "
                    f"slots, the two-frame rendezvous needs "
                    f"{2 * plan.frame_size[_module_type]}"
                )
                return False
        # Stagger this member's within-layer walk (own block first, then
        # the other owners round-robin) and rebuild the engine queue to
        # match; the producer has not started. Record identity stays
        # canonical by name, so barriers are unaffected. A single-member
        # group has no other owner to stagger against.
        if len(group) > 1:
            staggered = stagger_task_for_member(
                weight_copy_task, plan, owners, group, rank
            )
            if staggered != weight_copy_task:
                weight_copy_task = staggered
                self.weight_copy_task = staggered
                engine.set_weight_copy_queue(staggered)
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
        from batchgen.distributed.weight_replica_transport import in_frame_positions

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
        cached = self.replica_block_cache.get(key)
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
            self.replica_block_cache[key] = cached
        if cached is None:
            nbytes = int(
                core_engine.replica_control_block_bytes(
                    len(group), records_per_frame, num_types
                )
            )
            storage, memfd = allocate_node_shared_tensor(
                label=(
                    f"{shm_prefix}replica_block_"
                    f"{len(group)}x{records_per_frame}x{num_types}"
                ),
                rows=nbytes,
                width=1,
                dtype=torch.uint8,
                is_creator=local_rank == 0,
                exchange=exchange,
                barrier=dist.barrier,
            )
            cached = (storage.view(-1), memfd)
            self.replica_block_cache[key] = cached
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
        # mapping behind. Driver descriptors cannot be reopened through
        # /proc/<pid>/fd, so the sender passes them over the socket.
        import socket as _socket

        types = sorted(plan.frame_size)
        own_fds = {}
        own_bytes = {}
        field_layouts = {}
        for module_type in types:
            fd, mapped = engine.ring_segment_export_fd(module_type)
            own_fds[module_type] = int(fd)
            own_bytes[module_type] = int(mapped)
            field_layouts[module_type] = [
                (int(offset), int(stride), int(nbytes))
                for offset, stride, nbytes in
                engine.ring_field_layout(module_type)
            ]
        _mark("export")
        peer_fds = {t: [-1] * len(group) for t in types}
        peer_bytes = {t: [0] * len(group) for t in types}
        for module_type in types:
            peer_bytes[module_type][member_index] = own_bytes[module_type]
        listener = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
        sock_name = (
            f"\0{shm_prefix}replica-fd-{rank}"
        )
        try:
            listener.bind(sock_name)
            listener.listen(len(group))
            dist.barrier()
            payload = repr(
                (rank, types, [own_bytes[t] for t in types])
            ).encode()
            senders = []
            for member_rank in group:
                if member_rank == rank:
                    continue
                peer = _socket.socket(
                    _socket.AF_UNIX, _socket.SOCK_STREAM
                )
                peer.connect(
                    f"\0{shm_prefix}replica-fd-"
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
                            f"Rank {rank}: replica fd exchange from "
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
            engine.install_replica_plan(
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
            rank,
            " ".join(
                f"{n}={d:.2f}s/free={f:.1f}G" for n, d, f in _steps
            ),
        )
        if rank == group[0]:
            logging.info(
                "[REPLICA] installed: group=%s member=%d records/frame=%d "
                "layers/pass=%d fingerprint=%s",
                group,
                member_index,
                records_per_frame,
                layers_per_pass,
                record.list_fingerprint[:16],
            )
        self.replica_plan_installed = True
        return True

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
        from batchgen.distributed.weight_replica_transport import build_cross_node_plan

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

        from batchgen.ops.moe.stream_transport import StreamTransport
        from batchgen.distributed.weight_replica_group import derive_frame_plan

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

        StreamTransport.seam_broadcaster = _SeamBroadcaster()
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
        from batchgen.ops.moe.stream_transport import StreamTransport

        StreamTransport.seam_broadcaster = None
        stop_event = self.stop_event
        thread = self.thread
        if stop_event is None or thread is None:
            return
        stop_event.set()
        thread.join(timeout=10.0)
        if thread.is_alive():
            raise RuntimeError(
                "[XREPLICA] comm thread did not stop within 10 s"
            )
        self.stop_event = None
        self.thread = None
