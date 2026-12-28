"""Layer-wise streamed SP8 MoE for Kimi-K3 MXFP4 prefill.

TP8 attention replicates token rows inside one node, and the eight TP slots of
a node hold DISJOINT 112-expert shards of the layer.  The MoE is therefore
expert-parallel inside the node and communicates activations nowhere else:

    local row slice -> router + down-proj on the padded slice
    -> node-local all_gather(latent, scales for MXFP8, topk idx, topk weight)
    -> this rank's 112 experts over ALL node rows (non-owned -> -1)
    -> FP32 combine -> node-local reduce_scatter(SUM) -> this rank's rows
    -> norm + up-proj -> caller's all_gather_rows restores replicated hidden

Because the eight shards partition the 896 experts, every routed assignment of
the node is computed on exactly one rank, and the FP32 reduce-scatter sums the
eight disjoint partial latents.  The gathered latent is 3584-d, half the 7168
hidden, and the collectives never leave the node.

Expert ingress is sharded the same way: local TP rank ``g`` copies only its
contiguous 112-expert shard from host into ``local``, and phase two of the
prefetch copies that same shard into the ``compute`` buffer the grouped kernels
read.  Nothing all-gathers weights: a rank never holds an expert it does not
own, keeping per-layer memory proportional to the local expert shard.

Under the ``hierarchical_gdr`` transport the shard is fetched from host on one
source rank per local TP slot and replicated GPU-to-GPU to the other three
nodes over a dedicated cross-node group before that local-to-compute copy.
"""

from __future__ import annotations

import inspect
import math
import threading
import time
from types import SimpleNamespace
from typing import Optional

import logging

import torch
import torch.distributed as dist

from batchgen.ops.moe.stream_transport import StreamTransport
from batchgen.ops.moe.routing import gate_sigmoid_topk_mxfp8_bf16_cuda
from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import (
    ResidentEPMXFP4MoELayer,
    compact_dispatch_route_stats_by_chunk,
)
from batchgen.models.moonshotai.kimi_linear.k3.mxfp4_layout import (
    MXFP4_GROUP_SIZE,
    MXFP4_PACK_FACTOR,
    ROUTED_EXPERT_PROJECTIONS,
    routed_expert_module_shapes,
    routed_expert_tp_module_shapes,
    validate_routed_expert_slot,
)


# Match the C++ ``get_weights`` stall bound. Timing out the Python launch
# handoff earlier would strand peers in a payload broadcast while a cold source
# was still legitimately waiting for its host shard.
PREFETCH_HANDOFF_TIMEOUT_S = 300.0


def _profile_mark(marks):
    """Append one E0 boundary event, recorded on the current stream.

    Timing events are only ever RECORDED, never queried, in the layer and
    ingress paths: an ``elapsed_time`` or ``synchronize`` per layer would park
    the host on the very overlap this path exists to create.  The pairs are
    read exactly once, in :meth:`StreamedSP8MXFP4MoELayer.prefill_profile_snapshot`.
    """
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    marks.append(event)


class StreamedSP8LayerBuffer(StreamTransport):
    """Two reusable 112-expert MXFP4 shard buffers per GPU.

    The two buffers are roles, not a ping-pong pair: ``local`` is the ingress
    target that host copies and the cross-node broadcast write, ``compute``
    is the one the grouped marlin kernels read through the pointer arrays in
    :meth:`_make_shard`.  Both hold ``experts_per_rank`` experts, never the
    whole layer, so the pair costs about what one full layer used to.

    Prefetching layer ``L+1`` is split in two phases against that split:
    ingress into ``local`` starts as soon as layer ``L`` has been loaded, while
    the local-to-compute copy that overwrites ``compute`` is held back until the
    model thread confirms every layer-``L`` reader has been enqueued.
    """

    # Replica seam (engine-bound cross-node transport): when set, the copy
    # engine lands every member's shard in ring slots and this object issues
    # each frame's cross-node collective. It is called ONLY at this layer's
    # deterministic launch points (the model thread's gate), so every GPU keeps
    # one host launch order between TP8 and cross-node collectives.

    def __init__(
        self,
        *,
        core_engine,
        device,
        tp_group,
        tp_rank: int,
        tp_size: int,
        num_experts: int,
        intermediate_size: int,
        latent_size: int,
        acquire_batch_size: int,
        layer_indices=None,
        expert_weight_layout: str = "marlin",
        moe_top_k: int = 0,
        moe_tune_max_tokens: int = 0,
        scheme: str = "ep",
        arena=None,
    ):
        # How the group shares the layer's experts: "ep" streams whole experts
        # of a 1/group partition per rank; "tp" streams every expert at a
        # 1/group intermediate slice, landed in the ring by the copy engine's
        # plan as the fused kernel's four operands (native FP4 only).
        if scheme not in ("ep", "tp"):
            raise ValueError(f"streamed group scheme must be 'ep' or 'tp', got {scheme!r}")
        if scheme == "tp" and expert_weight_layout != "shuffled":
            raise ValueError(
                "a tensor-parallel streamed prefill MoE needs the native FP4 "
                f"(shuffled) store; this launch holds {expert_weight_layout!r}")
        self.scheme = scheme
        # Which bytes the host store holds, as the startup pass left them:
        # "marlin" (offline-repacked int32 words) or "shuffled" (trtllm-gen
        # native FP4 bytes, written in place by expert_store_shuffle). The
        # prefill MUST read the same bytes the decode reads - the store is one
        # byte set per launch - so this is declared, never inferred.
        if expert_weight_layout not in ("marlin", "shuffled"):
            raise ValueError(
                f"expert_weight_layout must be 'marlin' or 'shuffled' (the "
                f"startup pass leaves no linear-native store at serving "
                f"time), got {expert_weight_layout!r}")
        self.expert_weight_layout = expert_weight_layout
        # Layers share this buffer and its high-priority AG/RS streams plus
        # persistent overlap slot ring so communication allocations are reused
        # across all 92 MoE layers without per-layer churn.
        self.moe_comm_stream = None
        self.moe_ag_stream = None
        self.moe_rs_stream = None
        self.moe_shared_stream = None
        self._overlap_slots = None
        self._overlap_slot_spec = None
        self._pack_send_slots = None
        self._pack_send_slot_spec = None
        self._meta_unpack_slots = None
        self._meta_unpack_slot_spec = None
        self._nvls_rs_workspace = None
        self._nvls_rs_spec = None
        self._nvls_rs_unavailable = False
        self._front_weight_scratch = None
        self._cached_shuffled_shard = None
        # Routing top_k, needed to build the fused shard's MoE config under
        # the shuffled store; unused on marlin stores.
        self.moe_top_k = int(moe_top_k)
        if expert_weight_layout == "shuffled" and self.moe_top_k <= 0:
            raise ValueError(
                "shuffled expert store needs the routing top_k to build the "
                "fused prefill shard")
        # AutoTuner ceiling for the fused prefill runner: must cover the
        # largest chunk/stripe row count the forward will feed it.
        self.moe_tune_max_tokens = int(moe_tune_max_tokens)
        if expert_weight_layout == "shuffled" and self.moe_tune_max_tokens <= 0:
            raise ValueError(
                "shuffled expert store needs moe_tune_max_tokens (the prefill "
                "chunk row upper bound) to build the fused prefill shard")
        if tp_size <= 1 or num_experts % tp_size:
            raise ValueError(
                f"streamed SP8 requires num_experts divisible by TP size; "
                f"got experts={num_experts}, tp_size={tp_size}"
            )
        self.core_engine = core_engine
        self.device = device
        self.arena = arena
        self.tp_group = tp_group
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        # host_rdma: every rank pulls its own shard from its node's host
        # store. hierarchical_gdr (always the engine-bound seam, S4): the
        # copy engine lands every member's shard in the ring, so the layer
        # runs the same single-node ingress on every member.
        self._acquires_from_host = True
        self.num_experts = int(num_experts)
        if scheme == "tp":
            # Every rank holds every expert (its slice); nothing is unowned.
            self.experts_per_rank = self.num_experts
            self.expert_start = 0
        else:
            self.experts_per_rank = self.num_experts // self.tp_size
            self.expert_start = self.tp_rank * self.experts_per_rank
        self.intermediate_size = int(intermediate_size)
        self.latent_size = int(latent_size)
        self.acquire_batch_size = int(acquire_batch_size)
        if self.acquire_batch_size < 1:
            raise ValueError("streamed expert ring requires at least one slot")
        self.layer_indices = tuple(int(i) for i in (layer_indices or ()))
        self._next_layer = {
            current: following
            for current, following in zip(
                self.layer_indices, self.layer_indices[1:]
            )
        }
        self.shapes = (
            routed_expert_tp_module_shapes(
                self.intermediate_size, self.latent_size, self.tp_size)
            if scheme == "tp"
            else routed_expert_module_shapes(
                self.intermediate_size, self.latent_size)
        )
        # ``self.shapes`` is the RING SLOT contract (what ``get_weights``
        # returns, validated per expert). ``self.buffer_shapes`` is the layout
        # of ``local`` / ``compute``. Under the shuffled EP store the fused
        # kernel's gemm1 operand is [w3; w1] stacked on the output axis, so
        # ingress lands w3 and w1 directly in the two halves of one fused
        # ``g13_packed`` / ``g13_scale`` buffer: no per-layer
        # ``torch.cat((w3, w1))`` (1.31 GB/layer at K3 shapes) is allocated
        # and copied on the compute stream. Marlin stores keep the six
        # checkpoint-shaped tensors (their grouped kernels take one pointer
        # array per projection) and the TP scheme's ring slots already hold
        # the fused operands.
        self.fused_gate_up = (
            scheme == "ep" and expert_weight_layout == "shuffled"
        )
        self.buffer_shapes = self._buffer_shapes()
        self.local = None
        self.compute = None
        self._expert_offsets = torch.arange(
            self.experts_per_rank, dtype=torch.int64, device=self.device
        )
        is_cuda = torch.device(self.device).type == "cuda"
        self._prefetch_stream = torch.cuda.Stream(device=self.device) if is_cuda else None
        # ``self.local`` is the assembly source and is single-buffered too.
        # The next layer's ingress may only overwrite it once the previous
        # copy has read it, including when an explicit stream is supplied.
        self._local_free = torch.cuda.Event() if is_cuda else None
        self._pending = None
        # Ring slots of a whole-layer acquisition whose D2D copies were
        # enqueued but not yet known complete: (event after the copies,
        # module names). Released by ``_release_held_slots``.
        self._held_slots = None
        # Eager K3 buffer allocation: ``local`` + ``compute`` hold
        # 2 x experts_per_rank x one expert and live for the whole prefill phase,
        # inside configure_prefill, where the phase's ``mem_get_info`` budget
        # (and the prefix pool sized from it) sees them, instead of at the
        # first layer load after that budget was taken. CPU/meta devices
        # (unit tests) keep the lazy path.
        if is_cuda:
            self._allocate()

    def _buffer_shapes(self):
        """Per-expert shapes of the ``local`` / ``compute`` buffers."""
        if not self.fused_gate_up:
            return {name: list(shape) for name, shape in self.shapes.items()}
        fused = {}
        for suffix, fused_name in (
            (".weight_packed", "g13_packed"),
            (".weight_scale", "g13_scale"),
        ):
            gate = [int(s) for s in self.shapes["w1" + suffix]]
            up = [int(s) for s in self.shapes["w3" + suffix]]
            if gate != up:
                raise ValueError(
                    f"fused gate/up needs equal w1/w3 slots, got w1{suffix} "
                    f"{gate} and w3{suffix} {up}"
                )
            fused[fused_name] = [2 * up[0], *up[1:]]
        for name in ("w2.weight_packed", "w2.weight_scale"):
            fused[name] = [int(s) for s in self.shapes[name]]
        return fused

    def _allocate(self):
        if self.local is not None:
            return
        self._cached_shuffled_shard = None
        # Construction can run in inference mode, but these buffers are
        # also written by the background
        # prefetch thread after that loop starts.  Allocate them as ordinary
        # tensors so the asynchronous stream can update them outside
        # inference_mode on subsequent layers.
        with torch.inference_mode(False):
            def allocate(shape):
                size = (self.experts_per_rank, *shape)
                if self.arena is not None:
                    return self.arena.carve(size, torch.uint8)
                return torch.empty(size, dtype=torch.uint8, device=self.device)

            self.local = {k: allocate(v) for k, v in self.buffer_shapes.items()}
            self.compute = {k: allocate(v) for k, v in self.buffer_shapes.items()}

    @staticmethod
    def _new_high_priority_stream(device):
        try:
            return torch.cuda.Stream(device=device, priority=-1)
        except TypeError:
            return torch.cuda.Stream(device=device)

    @staticmethod
    def _new_normal_priority_stream(device):
        try:
            return torch.cuda.Stream(device=device, priority=0)
        except TypeError:
            return torch.cuda.Stream(device=device)

    def ensure_overlap_streams(self, device):
        """Return (ag_stream, rs_stream), creating high-priority streams once."""
        ag = self.moe_ag_stream
        rs = self.moe_rs_stream
        if ag is None or getattr(ag, "device", None) != device:
            ag = self._new_high_priority_stream(device)
            self.moe_ag_stream = ag
        if rs is None or getattr(rs, "device", None) != device:
            rs = self._new_high_priority_stream(device)
            self.moe_rs_stream = rs
        self.moe_comm_stream = ag
        return ag, rs

    def ensure_shared_stream(self, device):
        """Return a dedicated normal-priority stream (priority=0, C8-safe) for shared_expert."""
        s = self.moe_shared_stream
        if s is None or getattr(s, "device", None) != device:
            s = self._new_normal_priority_stream(device)
            self.moe_shared_stream = s
        return s

    def get_pack_send_slots(self, *, count, latent, k, device):
        """Return persistent 3-slot (q_wire, meta_wire) send buffers for _pack_routes."""
        meta_width = 8 * int(k) + int(latent) // 32
        key = (int(latent), meta_width, device)
        cached = self._pack_send_slots
        if (
            cached is not None
            and self._pack_send_slot_spec is not None
            and self._pack_send_slot_spec[0] == key
            and self._pack_send_slot_spec[1] >= int(count)
        ):
            return cached
        if cached is not None and torch.device(device).type == "cuda":
            cur = torch.cuda.current_stream(device)
            if self.moe_ag_stream is not None:
                cur.wait_stream(self.moe_ag_stream)
        self._pack_send_slots = None
        self._pack_send_slot_spec = None
        max_count = int(count)
        with torch.inference_mode(False):
            slots = [
                (
                    torch.empty((max_count, int(latent)), dtype=torch.uint8, device=device),
                    torch.empty((max_count, meta_width), dtype=torch.uint8, device=device),
                )
                for _ in range(3)
            ]
        self._pack_send_slots = slots
        self._pack_send_slot_spec = (key, max_count)
        return slots

    def get_meta_unpack_slots(self, *, count, tp, latent, k, device):
        """Return persistent 3-slot (sf, ids, weights) unpacked metadata buffers."""
        sf_cols = int(latent) // 32
        key = (int(tp), sf_cols, int(k), device)
        cached = self._meta_unpack_slots
        if (
            cached is not None
            and self._meta_unpack_slot_spec is not None
            and self._meta_unpack_slot_spec[0] == key
            and self._meta_unpack_slot_spec[1] >= int(count)
        ):
            return cached
        if cached is not None and torch.device(device).type == "cuda":
            cur = torch.cuda.current_stream(device)
            if self.moe_ag_stream is not None:
                cur.wait_stream(self.moe_ag_stream)
        self._meta_unpack_slots = None
        self._meta_unpack_slot_spec = None
        max_count = int(count)
        node_rows = max_count * int(tp)
        with torch.inference_mode(False):
            slots = [
                (
                    torch.empty((node_rows, sf_cols), dtype=torch.uint8, device=device),
                    torch.empty((node_rows, int(k)), dtype=torch.int32, device=device),
                    torch.empty((node_rows, int(k)), dtype=torch.float32, device=device),
                )
                for _ in range(3)
            ]
        self._meta_unpack_slots = slots
        self._meta_unpack_slot_spec = (key, max_count)
        return slots

    def _get_nvls_rs_workspace(self, *, max_rows: int, tp: int, latent: int, dtype, device):
        """Return persistent PrefillNvlsReduceScatterWorkspace when available, else None.

        Logs a single WARNING with the reason on unavailability and falls back to
        the FP32 ``dist.reduce_scatter_tensor`` path (never silent fallback).
        """
        if self._nvls_rs_unavailable or int(tp) <= 1:
            return None
        dev = torch.device(device)
        spec = (int(tp), int(latent), dev)
        cached = self._nvls_rs_workspace
        if (
            cached is not None
            and not cached.is_closed
            and self._nvls_rs_spec == spec
            and cached.max_rows >= int(max_rows)
        ):
            return cached
        if dtype != torch.bfloat16:
            logging.getLogger(__name__).warning(
                "[STREAMED_SP8_NVLS_RS] Prefill NVLS reduce-scatter requires bfloat16 "
                "(got %s); falling back to FP32 dist.reduce_scatter_tensor",
                dtype,
            )
            self._nvls_rs_unavailable = True
            return None
        if cached is not None:
            if dev.type == "cuda" and torch.cuda.is_available():
                cur = torch.cuda.current_stream(dev)
                if self.moe_rs_stream is not None:
                    cur.wait_stream(self.moe_rs_stream)
            cached.close()
            self._nvls_rs_workspace = None
            self._nvls_rs_spec = None
        try:
            from batchgen_kernels.moe.prefill_nvls_rs import (
                PrefillNvlsReduceScatterWorkspace,
            )

            ws = PrefillNvlsReduceScatterWorkspace(
                self.tp_group,
                dev,
                int(max_rows),
                int(latent),
            )
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            logging.getLogger(__name__).warning(
                "[STREAMED_SP8_NVLS_RS] Prefill NVLS reduce-scatter unavailable (%s); "
                "falling back to FP32 dist.reduce_scatter_tensor",
                reason,
            )
            self._nvls_rs_unavailable = True
            self._nvls_rs_workspace = None
            self._nvls_rs_spec = None
            return None
        self._nvls_rs_workspace = ws
        self._nvls_rs_spec = spec
        return ws

    def get_overlap_slots(
        self, *, count, tp, input_specs, latent, dtype, device, use_nvls_rs: bool = False
    ):
        """Return persistent (gather_slots[3], combine_slots) for _overlap_fused.

        Reused across all 92 MoE layers within a prefill phase; resized only if
        a later micro-batch arrives with a larger stripe count or different
        tensor contract, and released unconditionally in :meth:`release`.
        When ``use_nvls_rs`` is True, ``combine_slots`` is ``None`` (the NVLS
        workspace owns the 2 symmetric BF16 slots and zero FP32 combine buffer
        is allocated) and ``local_buf`` is BF16.
        """
        key = (int(tp), tuple(input_specs), int(latent), dtype, device, bool(use_nvls_rs))
        cached = self._overlap_slots
        if (
            cached is not None
            and self._overlap_slot_spec is not None
            and self._overlap_slot_spec[0] == key
            and self._overlap_slot_spec[1] >= int(count)
        ):
            return cached
        # Release previous slots before allocating replacements so they are
        # never co-live. Prior _overlap_fused calls already drained onto the
        # compute stream; order any side streams before dropping references.
        if cached is not None and torch.device(device).type == "cuda":
            cur = torch.cuda.current_stream(device)
            for s in (self.moe_ag_stream, self.moe_rs_stream):
                if s is not None:
                    cur.wait_stream(s)
        self._overlap_slots = None
        self._overlap_slot_spec = None
        max_count = int(count)
        node_rows = max_count * int(tp)
        local_dtype = torch.bfloat16 if use_nvls_rs else torch.float32
        with torch.inference_mode(False):
            gather_slots = [
                (
                    [
                        torch.empty((node_rows, *trailing), dtype=in_dtype, device=device)
                        for trailing, in_dtype in input_specs
                    ],
                    torch.empty((max_count, int(latent)), dtype=local_dtype, device=device),
                )
                for _ in range(3)
            ]
            combine_slots = (
                None
                if use_nvls_rs
                else [
                    (
                        torch.empty((node_rows, int(latent)), dtype=dtype, device=device),
                        torch.empty((node_rows, int(latent)), dtype=torch.float32, device=device),
                    )
                    for _ in range(2)
                ]
            )
        slots = (gather_slots, combine_slots)
        self._overlap_slots = slots
        self._overlap_slot_spec = (key, max_count)
        return slots

    def _copy_slot_into_local(self, local_offset: int, weights) -> None:
        """Enqueue one ring slot's D2D copies into ``self.local`` on the
        current (copy) stream. Under the fused layout w3 lands in rows [0, N)
        and w1 in rows [N, 2N) of the expert's gemm1 operand, byte-identical
        to ``torch.cat((w3, w1), dim=1)``."""
        local = self.local
        if self.fused_gate_up:
            rows = int(self.shapes["w3.weight_packed"][0])
            for suffix, fused_name in (
                (".weight_packed", "g13_packed"),
                (".weight_scale", "g13_scale"),
            ):
                fused = local[fused_name][local_offset]
                fused[:rows].copy_(weights["w3" + suffix])
                fused[rows:].copy_(weights["w1" + suffix])
            for name in ("w2.weight_packed", "w2.weight_scale"):
                local[name][local_offset].copy_(weights[name])
            return
        for tensor_name in self.shapes:
            local[tensor_name][local_offset].copy_(weights[tensor_name])

    def _release_held_slots(self) -> None:
        """Free the ring slots of the last whole-layer acquisition once the
        event after its D2D copies has completed. Called only where no other
        thread acquires: the prefetch worker owns the buffer between its
        start and its join, the model thread otherwise."""
        held = self._held_slots
        if held is None:
            return
        self._held_slots = None
        copied, names = held
        copied.synchronize()
        for module_name in names:
            self.core_engine.free_weights_buffer(module_name)

    def _acquire_local_shard(
        self,
        layer_idx: int,
        stream=None,
        cross_launch_gate=None,
        cross_launch_callback=None,
        profile_host=None,
    ):
        self._allocate()
        copy_stream = stream or torch.cuda.current_stream(self.device)
        profile = StreamedSP8MXFP4MoELayer
        enabled = profile._prefill_profile_enabled
        publish_profile_host = enabled and profile_host is None
        if enabled and profile_host is None:
            profile_host = SimpleNamespace(
                layer_idx=int(layer_idx),
                acquisition_start_s=None,
                acquisition_end_s=None,
                gate_open_s=None,
                order_wait_begin_s=None,
                order_wait_end_s=None,
                broadcast_enqueue_s=None,
            )
        self._release_held_slots()
        seam = self.seam_broadcaster
        if seam is not None:
            # The ring slots of this layer become PRESENT only after the frame's
            # cross-node collective lands, and that collective must be issued
            # at this layer's gate: open it, launch, hand the order back to the
            # model thread, and only then wait for the ring.
            if cross_launch_gate is not None and not cross_launch_gate():
                return
            seam.enqueue(int(layer_idx))
            if enabled:
                profile_host.broadcast_enqueue_s = time.perf_counter()
            if cross_launch_callback is not None:
                cross_launch_callback()
            cross_launch_gate = None
            cross_launch_callback = None
        if self._acquires_from_host:
            if enabled:
                profile_host.acquisition_start_s = time.perf_counter()
            names = [
                f"routed_expert_{layer_idx}_{expert_idx}"
                for expert_idx in range(
                    self.expert_start,
                    self.expert_start + self.experts_per_rank,
                )
            ]
            for begin in range(0, len(names), self.acquire_batch_size):
                acquired = []
                batch = names[begin:begin + self.acquire_batch_size]
                try:
                    with torch.cuda.stream(copy_stream):
                        for local_offset, module_name in enumerate(
                            batch, start=begin
                        ):
                            weights = self.core_engine.get_weights(
                                module_name
                            )
                            acquired.append(module_name)
                            validate_routed_expert_slot(
                                module_name, weights, self.shapes
                            )
                            self._copy_slot_into_local(local_offset, weights)
                    # A full-layer ring needs no mid-layer drain. Keep the
                    # leases until the prefetch worker or teardown observes
                    # the D2D completion event. A smaller ring must recycle
                    # slots between batches, including on partial failures.
                    if self.acquire_batch_size >= len(names):
                        copied = torch.cuda.Event()
                        copied.record(copy_stream)
                        self._held_slots = (copied, acquired)
                finally:
                    if self._held_slots is None:
                        copy_stream.synchronize()
                        for module_name in acquired:
                            self.core_engine.free_weights_buffer(module_name)
            if enabled:
                profile_host.acquisition_end_s = time.perf_counter()

        if cross_launch_gate is not None and not cross_launch_gate():
            return
        if cross_launch_callback is not None:
            cross_launch_callback()
        if publish_profile_host:
            profile._prefill_profile_host_records.append(profile_host)
        if getattr(profile, "verify_bytes_enabled", False):
            if self._held_slots is not None:
                # The whole-layer copies are guarded by an event, not a
                # drain; the debug byte sums must read landed bytes.
                self._held_slots[0].synchronize()
            sums = {
                tensor_name: int(
                    self.local[tensor_name].view(torch.uint8).long().sum().item()
                )
                for tensor_name in sorted(self.buffer_shapes)
            }
            logging.warning(
                "[SEAM_VERIFY] layer=%d expert_start=%d %s",
                int(layer_idx), int(self.expert_start),
                " ".join(f"{k}={v}" for k, v in sums.items()),
            )

    def _assemble_compute_shard(self, stream=None):
        """Phase two: publish the ingressed shard to the compute buffer.

        A same-rank device-to-device copy, NOT a node-local weight all-gather.
        The eight TP slots of a node own disjoint expert ranges and the MoE is
        expert-parallel over them, so a rank never needs another rank's
        weights; gathering all 896 experts onto every GPU was the ~12 GiB and
        896-tiny-GEMM cost this path exists to avoid.
        """
        copy_stream = stream or torch.cuda.current_stream(self.device)
        with torch.cuda.stream(copy_stream):
            for tensor_name in self.buffer_shapes:
                self.compute[tensor_name].copy_(self.local[tensor_name])
        # Record on whichever stream ran the copies: ``self.local`` is only
        # free for the next layer's ingress once they have consumed it.
        self._local_free.record(copy_stream)

    def _make_shard(self):
        if self.expert_weight_layout == "shuffled":
            return self._make_shard_shuffled()
        packed = {}
        scales = {}
        for projection in ROUTED_EXPERT_PROJECTIONS:
            packed_name = projection + ".weight_packed"
            scale_name = projection + ".weight_scale"
            if projection in ("w1", "w3"):
                n_out, k_in = self.intermediate_size, self.latent_size
            else:
                n_out, k_in = self.latent_size, self.intermediate_size

            packed[projection] = self._offline_marlin_packed_view(
                self.compute[packed_name], n_out, k_in
            )
            scale_u8 = self.compute[scale_name].view(
                self.experts_per_rank, k_in // MXFP4_GROUP_SIZE, n_out
            )
            scales[projection] = scale_u8

        return SimpleNamespace(
            num_local=self.experts_per_rank,
            N=self.intermediate_size,
            K_latent=self.latent_size,
            gate_B_ptrs=self._ptrs(packed["w1"]),
            gate_scales_ptrs=self._ptrs(scales["w1"]),
            up_B_ptrs=self._ptrs(packed["w3"]),
            up_scales_ptrs=self._ptrs(scales["w3"]),
            down_B_ptrs=self._ptrs(packed["w2"]),
            down_scales_ptrs=self._ptrs(scales["w2"]),
            # Stacked Marlin-order views [E, k//16, n*2] int32 / [E, k//32, n]
            # uint8 for the prefill dequant-once staging (k3_prefill_dequant_once).
            marlin_packed=packed,
            marlin_scales=scales,
            # Keep all storage alive for the grouped kernel pointer arrays.
            _tensors=(self.compute,),
        )

    def _make_shard_shuffled(self):
        """Fused shard from the SHUFFLED ring slots: the startup pass left
        trtllm-gen shuffled bytes in the checkpoint-shaped containers, so the
        weight pack is assembled by pure byte views — no permute, no
        interleave, no dequant. The returned shard exposes ``run_fused`` (the
        decode contract) and the chunked prefill path feeds whole chunks
        through it; no marlin pointer arrays exist.

        ``self.compute`` has fixed virtual addresses for the entire prefill
        phase, so the weight pack and shard wrapper are built once per
        allocation and reused across all 92 MoE layers.
        """
        cached = self._cached_shuffled_shard
        if cached is not None and cached._tensors[0] is self.compute:
            return cached
        from batchgen.ops.moe.fused_moe_mxfp4_flashinfer import (
            FlashinferTrtllmLayerShard,
            _get_moe_layer,
            _moe_config,
        )
        from flashinfer.fused_moe import api as fapi
        from flashinfer.fused_moe.prepare import (
            _activation_param_view,
            _normalize_activation,
        )

        E = self.experts_per_rank
        K = self.latent_size
        dev = self.device
        if self.scheme == "tp":
            # The ring slots already hold this rank's operands (copy plan):
            # gate/up interleaved [2n, K/2], down [K, n/2], flat scales.
            N = self.intermediate_size // self.tp_size
            g1_w = self.compute["gemm1.packed"].view(E, 2 * N, K // MXFP4_PACK_FACTOR)
            g1_s = self.compute["gemm1.scale"].view(E, -1)
            w2p = self.compute["gemm2.packed"].view(E, -1)
            w2s = self.compute["gemm2.scale"].view(E, -1)
        else:
            # Ingress already laid the gemm1 operand out as [w3; w1] in one
            # fused buffer (``_copy_slot_into_local``): views only, no cat.
            N = self.intermediate_size
            g1_w = self.compute["g13_packed"].view(E, 2 * N, K // MXFP4_PACK_FACTOR)
            g1_s = self.compute["g13_scale"].view(E, -1)
            w2p = self.compute["w2.weight_packed"].view(E, -1)
            w2s = self.compute["w2.weight_scale"].view(E, -1)
        view = {
            "gemm1_weights": g1_w,
            "gemm1_weights_scale": g1_s.view(torch.float8_e4m3fn).reshape(
                E, 2 * N, K // MXFP4_GROUP_SIZE),
            "gemm2_weights": w2p.reshape(E, K, N // MXFP4_PACK_FACTOR),
            "gemm2_weights_scale": w2s.view(torch.float8_e4m3fn).reshape(
                E, K, N // MXFP4_GROUP_SIZE),
        }
        ones = torch.ones(E, device=dev, dtype=torch.float32)
        view["output1_scale_scalar"] = ones
        view["output1_scale_gate_scalar"] = ones
        view["output2_scale_scalar"] = ones
        cfg = _moe_config(self.num_experts, self.moe_top_k, E,
                          self.expert_start, K, N,
                          tune_max_num_tokens=self.moe_tune_max_tokens)
        act = _normalize_activation(cfg.activation)
        view.update(_activation_param_view(act, E, dev))
        wpack = fapi.MoEWeightPack()
        wpack.prepare_for("trtllm_fp4_routed", view)
        layer = _get_moe_layer(cfg, dev)
        shard = FlashinferTrtllmLayerShard(
            E, N, K, layer, cfg.quant, wpack, view, arena=self.arena
        )
        shard.expert_weight_layout = "shuffled"
        # Keep the compute buffers alive alongside the views.
        shard._tensors = (self.compute, view)
        self._cached_shuffled_shard = shard
        return shard

    def _wait_pending(self):
        pending = self._pending
        if pending is None:
            return
        pending.thread.join(PREFETCH_HANDOFF_TIMEOUT_S)
        if pending.thread.is_alive():
            raise RuntimeError(
                f"streamed-SP8 prefetch of layer {pending.layer_idx} did not "
                f"finish within {PREFETCH_HANDOFF_TIMEOUT_S:.0f}s"
            )
        # Once the thread has terminated this pending object can never become
        # usable again. Clear it before surfacing an error so phase teardown
        # does not re-raise the same failure and retain the GPU buffers.
        self._pending = None
        if pending.error is not None:
            raise RuntimeError(
                f"streamed-SP8 prefetch of layer {pending.layer_idx} failed"
            ) from pending.error
        # The prefetch stream owns the compute-buffer writes.  Make the caller's
        # compute stream wait without a device-wide synchronize.  A teardown
        # cancellation deliberately skips that write, so it has no ready event
        # to wait on.
        if not pending.cancelled:
            torch.cuda.current_stream(self.device).wait_event(pending.ready)

    def begin_prefetch_next(self, layer_idx: int):
        """Start host->HBM ingress for the next MoE layer.

        Phase one of the prefetch. Both transports call it right after the
        current layer is loaded, so host and ring-to-local acquisition starts
        at the earliest possible point. It precedes grouped MoE and writes only
        ``self.local``, which no compute kernel reads. Hierarchical GDR parks
        the worker thread on :meth:`allow_cross_launch` before its cross-node
        collectives so the model thread still issues every TP8 collective of
        the current layer first, preserving one global host launch order. The
        copy that overwrites ``self.compute`` is parked until
        :meth:`allow_full_overwrite`, which the MoE forward now grants BEFORE
        that gate opens.

        The call is intentionally non-blocking for the model thread.  The
        C++ ``get_weights`` binding releases the GIL while waiting for the
        daemon, and the dedicated weight process group keeps these gathers
        independent of TP attention collectives.
        """
        next_layer = self._next_layer.get(int(layer_idx))
        if next_layer is None:
            return
        if self._pending is not None:
            raise RuntimeError(
                f"streamed-SP8 prefetch already pending for "
                f"layer {self._pending.layer_idx}"
            )

        pending = SimpleNamespace(
            layer_idx=next_layer,
            error=None,
            ready=torch.cuda.Event(),
            compute_done=torch.cuda.Event(),
            # NCCL_LAUNCH_ORDER_IMPLICIT preserves overlap only when every
            # communicator launch has one deterministic host order. The gate
            # below proves every TP8 collective of the current layer was issued
            # before any cross-node collective; this handoff proves all
            # cross-node broadcasts have been issued before the model thread is
            # allowed to issue the next layer's attention all-reduce.
            cross_launch_allowed=(
                threading.Event()
                if self.seam_broadcaster is not None
                else None
            ),
            cross_launch_enqueued=(
                threading.Event()
                if self.seam_broadcaster is not None
                else None
            ),
            overwrite_allowed=threading.Event(),
            cancelled=False,
            thread=None,
            profile_host=(
                SimpleNamespace(
                    layer_idx=int(next_layer),
                    acquisition_start_s=None,
                    acquisition_end_s=None,
                    gate_open_s=None,
                    order_wait_begin_s=None,
                    order_wait_end_s=None,
                    broadcast_enqueue_s=None,
                )
                if StreamedSP8MXFP4MoELayer._prefill_profile_enabled
                else None
            ),
        )

        def open_cross_launch():
            """Hold phase one's collectives until the model thread's gate."""
            if not pending.cross_launch_allowed.wait(
                PREFETCH_HANDOFF_TIMEOUT_S
            ):
                raise RuntimeError(
                    f"streamed-SP8 prefetch of layer {next_layer} was not "
                    "released for cross-node launch within "
                    f"{PREFETCH_HANDOFF_TIMEOUT_S:.0f}s"
                )
            return not pending.cancelled

        def run():
            try:
                torch.cuda.set_device(self.device)
                # WAR on ``self.local``: the previous layer's assembly copy
                # reads it. Order this layer's ingress after that copy.
                self._prefetch_stream.wait_event(self._local_free)
                # Local-shard acquisition writes ``self.local`` only, which no
                # compute kernel reads, so it overlaps the current layer.  Its
                # host phase starts here; its cross-node phase waits on the
                # gate.
                self._acquire_local_shard(
                    next_layer,
                    stream=self._prefetch_stream,
                    cross_launch_gate=(
                        open_cross_launch
                        if pending.cross_launch_allowed is not None
                        else None
                    ),
                    cross_launch_callback=(
                        pending.cross_launch_enqueued.set
                        if pending.cross_launch_enqueued is not None
                        else None
                    ),
                    profile_host=pending.profile_host,
                )
                self._release_held_slots()
                # ``self.compute`` is overwritten below.  Park here until the
                # model thread has enqueued every current-layer reader and
                # recorded the compute-stream event that covers them.
                pending.overwrite_allowed.wait()
                if pending.cancelled:
                    return
                self._prefetch_stream.wait_event(pending.compute_done)
                self._assemble_compute_shard(stream=self._prefetch_stream)
                if pending.profile_host is not None:
                    StreamedSP8MXFP4MoELayer._prefill_profile_host_records.append(
                        pending.profile_host
                    )
                pending.ready.record(self._prefetch_stream)
            except BaseException as exc:  # re-raise on the model thread
                pending.error = exc
            finally:
                # A thread that has terminated will never issue another cross
                # collective, whether it failed, was cancelled or completed
                # normally.  Release the handoff unconditionally so the model
                # thread can never be parked by a dead worker.
                if pending.cross_launch_enqueued is not None:
                    pending.cross_launch_enqueued.set()

        pending.thread = threading.Thread(
            target=run,
            name=f"k3-sp8-prefetch-{next_layer}",
            daemon=True,
        )
        self._pending = pending
        pending.thread.start()

    def allow_cross_launch(self):
        """Let the pending prefetch issue its cross-node collectives.

        Must be called on the model thread at the very END of the layer's MoE
        serving branch, i.e. once EVERY TP8 collective of the current layer --
        the latent/routing gathers, the reduce-scatter, the routed-output
        all-gather and the shared-expert all-reduce -- has been issued.  E1
        showed that opening the gate mid-layer only relocates the peers' wait
        into the next TP8 collective, because implicit launch ordering turns
        the host order into launch-completion edges.  Opening it last leaves
        the cross-node payloads overlapping the next layer's attention compute
        instead, and the worker thread has still issued neither the status
        broadcast nor the six payload broadcasts before this point.

        Host-RDMA has no cross-node communicator and is a no-op here.
        """
        pending = self._pending
        if pending is None or pending.cross_launch_allowed is None:
            return
        if (
            pending.profile_host is not None
            and pending.profile_host.gate_open_s is None
        ):
            pending.profile_host.gate_open_s = time.perf_counter()
        pending.cross_launch_allowed.set()

    def order_tp_collective_after_cross_launch(self):
        """Issue the next TP8 collective after every cross-node launch.

        Installed by the PSM on every attention module and called immediately
        before the prefill attention TP all-reduce, which is the first TP8
        collective after the gate opened at the end of the previous layer's
        MoE.  ``NCCL_LAUNCH_ORDER_IMPLICIT=1`` turns this deterministic host
        order into CUDA launch-completion edges while still permitting the two
        communicator families to execute concurrently on CUDA 12.3+, so the
        payloads stay in flight across the whole attention compute.  Waiting
        for ingress COMPLETION here would serialize every next-layer weight
        transfer before that all-reduce and destroy the overlap.

        Host-RDMA has no cross-node GPU collective and is a no-op here.
        """
        pending = self._pending
        if pending is None or pending.cross_launch_enqueued is None:
            return
        # Every layer's attention calls this, so a dense layer between two MoE
        # layers would re-enter an already satisfied handoff. Keep the FIRST
        # sample -- the one that actually waited -- instead of overwriting it
        # with the zero-cost re-entry.
        if (
            pending.profile_host is not None
            and pending.profile_host.order_wait_begin_s is None
        ):
            pending.profile_host.order_wait_begin_s = time.perf_counter()
        if not pending.cross_launch_enqueued.wait(PREFETCH_HANDOFF_TIMEOUT_S):
            raise RuntimeError(
                f"streamed-SP8 prefetch of layer {pending.layer_idx} did not "
                "issue its cross-node collectives within "
                f"{PREFETCH_HANDOFF_TIMEOUT_S:.0f}s"
            )
        if pending.error is not None:
            # Join and clear the failed object before surfacing it. Otherwise
            # phase teardown would observe the same poisoned pending state and
            # raise a second time before releasing the layer buffers.
            self._wait_pending()
        if (
            pending.profile_host is not None
            and pending.profile_host.order_wait_end_s is None
        ):
            pending.profile_host.order_wait_end_s = time.perf_counter()

    def allow_full_overwrite(self):
        """Phase two: let the pending prefetch overwrite ``self.compute``.

        Record on the model stream after the final read of expert weights.
        Reduce-scatter consumes a separate FP32 buffer and can still be pending.

        This grant now PRECEDES :meth:`allow_cross_launch`; the worker still
        reaches the assembly only after its cross-node broadcasts, which are
        enqueued ahead of it on the same prefetch stream.
        """
        pending = self._pending
        if pending is None or pending.overwrite_allowed.is_set():
            return
        pending.compute_done.record(torch.cuda.current_stream(self.device))
        pending.overwrite_allowed.set()

    def release(self):
        """Release all prefill-owned GPU buffers, persistent overlap slots,
        NVLS reduce-scatter workspace, front-weight scratch, and cached shard
        views so decode retains 0 B."""
        for stream in (self.moe_ag_stream, self.moe_rs_stream, self.moe_shared_stream):
            if stream is not None and hasattr(stream, "synchronize"):
                stream.synchronize()
        nvls_ws = self._nvls_rs_workspace
        self._nvls_rs_workspace = None
        self._nvls_rs_spec = None
        self._nvls_rs_unavailable = False
        if nvls_ws is not None:
            nvls_ws.close()
        if self._cached_shuffled_shard is not None:
            release_shard = getattr(self._cached_shuffled_shard, "release", None)
            if callable(release_shard):
                release_shard()
            self._cached_shuffled_shard = None
        self._overlap_slots = None
        self._overlap_slot_spec = None
        self._pack_send_slots = None
        self._pack_send_slot_spec = None
        self._meta_unpack_slots = None
        self._meta_unpack_slot_spec = None
        self._front_weight_scratch = None
        self.local = None
        self.compute = None
        self.moe_ag_stream = None
        self.moe_rs_stream = None
        self.moe_shared_stream = None
        self.moe_comm_stream = None

    def close(self):
        """Drain a pending prefetch and release all prefill buffers before teardown."""
        pending = self._pending
        if pending is not None:
            # A forward that raised between the phases would otherwise leave
            # the worker parked on a handshake forever.  The grant order is now
            # REVERSED -- ``allow_full_overwrite`` runs inside the MoE forward
            # and ``allow_cross_launch`` at the end of the serving branch -- so
            # a granted overwrite no longer implies a granted cross launch.
            # Check both, and cancel rather than grant: the phase is ending,
            # and neither the peers' broadcasts nor the ingress the assembly
            # follows may ever complete on the other ranks.
            cross_ungranted = (
                pending.cross_launch_allowed is not None
                and not pending.cross_launch_allowed.is_set()
            )
            if cross_ungranted or not pending.overwrite_allowed.is_set():
                pending.cancelled = True
                if pending.cross_launch_allowed is not None:
                    pending.cross_launch_allowed.set()
                pending.overwrite_allowed.set()
        self._wait_pending()
        self._release_held_slots()
        if self._prefetch_stream is not None:
            self._prefetch_stream.synchronize()
        self.release()

    def _ptrs(self, tensor: torch.Tensor) -> torch.Tensor:
        stride_bytes = tensor[0].numel() * tensor.element_size()
        return self._expert_offsets.mul(stride_bytes).add(tensor.data_ptr())

    @staticmethod
    def _offline_marlin_packed_view(
        packed_u8: torch.Tensor,
        n_out: int,
        k_in: int,
    ) -> torch.Tensor:
        # The ring slot preserves the checkpoint-shaped uint8 ABI, but its
        # linear bytes are already offline-Marlin int32 words.
        return packed_u8.view(torch.int32).reshape(
            packed_u8.shape[0], k_in // 16, n_out * 2
        )

    def _load_layer_bytes(self, layer_idx: int):
        """Make one layer's shard bytes ready in ``self.compute``."""
        if self._pending is not None:
            if self._pending.layer_idx != int(layer_idx):
                raise RuntimeError(
                    f"streamed-SP8 expected prefetched layer "
                    f"{self._pending.layer_idx}, requested {layer_idx}"
                )
            self._wait_pending()
        else:
            # Even the first layer uses the ingress stream. Respect prior
            # users of the buffers, then order assembly after ingress.
            compute = torch.cuda.current_stream(self.device)
            self._prefetch_stream.wait_stream(compute)
            self._acquire_local_shard(layer_idx, stream=self._prefetch_stream)
            self._assemble_compute_shard(stream=self._prefetch_stream)
            compute.wait_stream(self._prefetch_stream)

    def load(self, layer_idx: int):
        self._load_layer_bytes(layer_idx)
        return self._make_shard()

    def participate_empty_prefill_pass(self):
        """Join one hierarchical weight schedule without running model math.

        A physical TP8 node can own no rows for an otherwise valid admission.
        Its ranks still belong to the cross-node weight-broadcast groups, so
        they must join every layer's ingress in the same order as populated
        nodes.  This transport-only drive deliberately skips attention, routed
        and shared expert compute, scale expansion, and logits.
        """
        if self.seam_broadcaster is None:
            raise RuntimeError(
                "transport-only streamed-SP8 participation requires the "
                "hierarchical-GDR replica seam"
            )
        if self._pending is not None:
            raise RuntimeError(
                "transport-only streamed-SP8 pass started with a pending layer"
            )

        for layer_idx in self.layer_indices:
            self._load_layer_bytes(layer_idx)
            self.begin_prefetch_next(layer_idx)
            # No kernel reads ``self.compute`` on this node. Release assembly
            # first, then the cross launch, matching the populated MoE branch's
            # handshake order without issuing any node-local collectives.
            self.allow_full_overwrite()
            self.allow_cross_launch()

        if self._pending is not None:
            raise RuntimeError(
                "transport-only streamed-SP8 pass left a pending layer"
            )


class StreamedSP8MXFP4MoELayer(StreamTransport):
    """SP8 routed path for one K3 MoE layer."""

    _prefill_profile_enabled = False
    _prefill_profile_forward_calls = 0
    # Real rows this rank owns after the node row split -- NOT multiplied by
    # top_k, because expert ownership is skewed and a rank computes the
    # assignments of its 112 experts over ALL node rows, not of its own rows.
    _prefill_profile_input_rows = 0
    # Assignments this rank actually computed, i.e. routed to one of its own
    # ``expert_shard_size`` experts, padding excluded.  The eight shards of a
    # node partition the 896 experts, so summing this over the node's ranks
    # must equal ``node_routed_assignments`` exactly -- no duplicates, no gaps.
    _prefill_profile_routed_assignments = 0
    # num_rows * top_k for the node, replicated identically on all eight ranks.
    _prefill_profile_node_routed_assignments = 0
    _prefill_profile_expert_shard_size = 0
    _prefill_profile_grouped_chunks = 0
    _prefill_profile_active_experts = 0
    _prefill_profile_striped_layers = 0
    _prefill_profile_wall_s = 0.0
    # Cross-node weight transport evidence (hierarchical_gdr). Counted by
    # StreamedSP8LayerBuffer, which owns the broadcasts; zero/False proves the
    # host_rdma path ran no cross-node collective on this rank.
    _prefill_profile_cross_broadcast_calls = 0
    _prefill_profile_cross_broadcast_bytes = 0
    _prefill_profile_cross_source = False
    _prefill_profile_cross_status_calls = 0
    _prefill_profile_cross_status_failures = 0
    # E0 span evidence.  Every entry is a COMPLETE record: a layer or a
    # broadcast that returned early, was cancelled or raised publishes nothing,
    # so the snapshot never has to interpret a half pair.
    #
    # ``_prefill_profile_layer_marks`` holds one nine-event boundary sequence
    # per non-empty layer, recorded on the compute stream:
    #   0 layer start       1/2 activation gathers start/end
    #   3/4 grouped + FP32 combine start/end
    #   5 post-ingress-wait 6/7 reduce-scatter start/end
    #   8 post-MoE layer end
    _prefill_profile_layer_marks = []
    # One compute-stream event pair around ``buffer.load`` per MoE layer.  The
    # end event is ordered after the pending-ready wait installed by ``load``,
    # so this captures the GPU readiness bubble that host wall timing misses.
    _prefill_profile_load_spans = []
    # One (start, end) pair per completed six-tensor payload broadcast, on the
    # ingress stream.  Empty on host_rdma, which runs no cross-node collective.
    _prefill_profile_broadcast_spans = []
    # Additional compute-stream spans used to localize the residual W1 gap.
    # The events are recorded only while the explicit K3 prefill profiler is
    # enabled and are queried only after prefill has completed, so they add no
    # per-layer synchronize and preserve the overlap being measured.
    _prefill_profile_span_names = (
        "grouped_expert_path",
        "grouped_combine",
        "routed_output_gather",
        "shared_input_gather",
        "shared_expert",
        "shared_expert_reduce",
        "moe_serving_total",
        "kda_attention",
        "mla_attention",
        "dsa_indexer",
        "dsa_sparse_attn",
        "mla_kv_offload",
        "attention_reduce",
        "dense_mlp",
        "self_depth_mix",
        "mlp_depth_mix",
        "output_depth_mix",
        # Sub-spans inside kda_attention and grouped_expert_path.
        "kda_project",
        "kda_conv",
        "kda_chunk",
        "kda_output",
        "grouped_dispatch",
        "grouped_s1",
        "grouped_s3",
        # Once-per-layer BF16 staging of the shard (dequant_once prefill path).
        "grouped_dequant_once",
    )
    _prefill_profile_named_spans = {
        name: [] for name in _prefill_profile_span_names
    }
    # Host ``perf_counter`` timestamps for one ingress. The async record is
    # published after assembly; its order-wait timestamps may be filled later
    # by the following attention layer. The first synchronous layer has no
    # gate/order-wait timestamps but still records acquisition and enqueue.
    _prefill_profile_host_records = []
    # Optional batch-level correctness trace.  Each record keeps only a GPU
    # scalar, not the activation tensor: the finite reduction is enqueued on
    # the model stream and read once after prefill, so diagnostics do not add
    # a host synchronization at every layer boundary.
    _prefill_finite_checks = []

    # Byte-verification (debug_state.k3_seam_verify_bytes):
    # after every layer's local-shard acquisition, log one uint64 sum per
    # tensor of the aggregated ``local`` buffer. The slot-group members
    # [s, 8+s, 16+s, 24+s] assemble the same shard from full-replica stores,
    # so equal sums across members prove the transport delivered the exact
    # bytes, independent of decode nondeterminism.

    @classmethod
    def reset_prefill_profile(cls, enabled: bool) -> None:
        cls._prefill_profile_enabled = bool(enabled)
        cls._prefill_profile_forward_calls = 0
        cls._prefill_profile_input_rows = 0
        cls._prefill_profile_routed_assignments = 0
        cls._prefill_profile_node_routed_assignments = 0
        cls._prefill_profile_expert_shard_size = 0
        cls._prefill_profile_grouped_chunks = 0
        cls._prefill_profile_active_experts = 0
        cls._prefill_profile_striped_layers = 0
        cls._prefill_profile_wall_s = 0.0
        cls._prefill_profile_cross_broadcast_calls = 0
        cls._prefill_profile_cross_broadcast_bytes = 0
        cls._prefill_profile_cross_source = False
        cls._prefill_profile_cross_status_calls = 0
        cls._prefill_profile_cross_status_failures = 0
        # Replaced, not cleared in place: a snapshot already handed to the
        # caller keeps the records it aggregated from.
        cls._prefill_profile_layer_marks = []
        cls._prefill_profile_load_spans = []
        cls._prefill_profile_broadcast_spans = []
        cls._prefill_profile_host_records = []
        cls._prefill_finite_checks = []
        cls._prefill_profile_named_spans = {
            name: [] for name in cls._prefill_profile_span_names
        }

    # Routed-expert kernel for the chunked prefill paths: "dequant_once" stages
    # the layer's shard as BF16 once and runs grouped BF16 GEMMs (H200: 8.7 ms
    # per 65K-row chunk vs 25.5 ms for the M16 Marlin path, kernel-dev
    # k3_routed_mxfp4 v1); "marlin" keeps the grouped M16 Marlin kernels.
    # ``debug_state.k3_prefill_routed_kernel`` overrides it for the server.
    prefill_routed_kernel = "dequant_once"

    @classmethod
    def prefill_routed_kernel_selected(cls) -> str:
        from batchgen.models.wrappers.attention import AttnWrapperBase

        debug = AttnWrapperBase.current_phase_state().batchgen_debug or {}
        choice = str(debug.get("k3_prefill_routed_kernel", cls.prefill_routed_kernel)).strip().lower()
        if choice not in {"dequant_once", "marlin"}:
            raise ValueError(
                f"k3_prefill_routed_kernel must be 'dequant_once' or 'marlin', got {choice!r}"
            )
        return choice

    @classmethod
    def prefill_dequant_once(cls, shard, device, profile):
        """BF16-stage ``shard`` for this layer's prefill, or None for the Marlin path."""
        if getattr(shard, "expert_weight_layout", "marlin") == "shuffled":
            raise RuntimeError(
                "prefill_dequant_once on a shuffled expert store: the fused "
                "FP4 path owns these shards (no weight dequant in the "
                "forward); this is a dispatch bug")
        if cls.prefill_routed_kernel_selected() != "dequant_once":
            return None
        from batchgen.models.moonshotai.kimi_linear.k3.k3_prefill_dequant_once import K3PrefillDequantOnce

        span = cls.begin_profile_span() if profile else None
        staged = K3PrefillDequantOnce(shard, device)
        if profile:
            cls.end_profile_span("grouped_dequant_once", span)
        return staged

    @classmethod
    def prefill_finite_check_enabled(cls) -> bool:
        """Return whether the current batch requested the finite trace."""
        from batchgen.models.wrappers.attention import AttnWrapperBase

        debug = AttnWrapperBase.current_phase_state().batchgen_debug or {}
        enabled = debug.get("k3_prefill_finite_check", False)
        if isinstance(enabled, str):
            enabled = enabled.strip().lower() in {"1", "true", "yes", "on"}
        return bool(enabled)

    @classmethod
    def record_prefill_finite_check(
        cls, layer_idx: int, stage: str, tensor: torch.Tensor
    ) -> None:
        """Queue one non-synchronizing finite check for a diagnostic batch."""
        if not cls.prefill_finite_check_enabled():
            return
        cls._prefill_finite_checks.append({
            "layer": int(layer_idx),
            "stage": str(stage),
            "all_finite": torch.isfinite(tensor).all(),
        })

    @classmethod
    def prefill_finite_check_snapshot(cls) -> dict:
        records = [
            {
                "layer": record["layer"],
                "stage": record["stage"],
                "all_finite": bool(record["all_finite"].item()),
            }
            for record in cls._prefill_finite_checks
        ]
        first_nonfinite = next(
            (record for record in records if not record["all_finite"]),
            None,
        )
        return {
            "enabled": bool(records),
            "count": len(records),
            "first_nonfinite": first_nonfinite,
            "records": records,
        }

    @classmethod
    def begin_profile_span(cls):
        """Record one asynchronous start event for an external K3 span."""
        if not cls._prefill_profile_enabled:
            return None
        marks = []
        _profile_mark(marks)
        return marks[0]

    @classmethod
    def end_profile_span(cls, name: str, start) -> None:
        """Publish a complete external span without synchronizing the device."""
        if start is None:
            return
        if name not in cls._prefill_profile_named_spans:
            raise ValueError(f"unknown streamed-SP8 profile span {name!r}")
        marks = [start]
        _profile_mark(marks)
        cls._prefill_profile_named_spans[name].append(tuple(marks))

    @staticmethod
    def _profile_span_stats(samples_ms) -> dict:
        """count / sum / p50 / p95 of one span family, in milliseconds."""
        samples = sorted(samples_ms)
        count = len(samples)
        if count == 0:
            return {"count": 0, "sum_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}

        def percentile(fraction):
            # Nearest-rank: the reported value is always an observed sample and
            # is reproducible across ranks without an interpolation rule.
            return samples[min(count - 1, math.ceil(fraction * count) - 1)]

        return {
            "count": count,
            "sum_ms": float(sum(samples)),
            "p50_ms": float(percentile(0.50)),
            "p95_ms": float(percentile(0.95)),
        }

    @classmethod
    def prefill_profile_snapshot(cls) -> dict:
        def scalar(value):
            # Routed-assignment evidence is accumulated on the GPU so the
            # profiler does not synchronize once per layer. Prefill has already
            # completed when this snapshot is emitted, so one final scalar read
            # preserves exact accounting without perturbing the measured path.
            return (
                int(value.item())
                if isinstance(value, torch.Tensor)
                else value
            )

        marks = cls._prefill_profile_layer_marks
        loads = cls._prefill_profile_load_spans
        broadcasts = cls._prefill_profile_broadcast_spans
        def boundary_ms(first, second):
            return [
                record[first].elapsed_time(record[second])
                for record in marks
            ]

        def host_span_ms(start_name, end_name):
            return [
                (getattr(record, end_name) - getattr(record, start_name))
                * 1000.0
                for record in cls._prefill_profile_host_records
                if getattr(record, start_name) is not None
                and getattr(record, end_name) is not None
            ]

        snapshot = {
            "enabled": cls._prefill_profile_enabled,
            "forward_calls": cls._prefill_profile_forward_calls,
            "input_rows": cls._prefill_profile_input_rows,
            "routed_assignments": scalar(
                cls._prefill_profile_routed_assignments
            ),
            "node_routed_assignments": (
                cls._prefill_profile_node_routed_assignments
            ),
            "expert_shard_size": cls._prefill_profile_expert_shard_size,
            "grouped_chunks": cls._prefill_profile_grouped_chunks,
            "active_experts": scalar(cls._prefill_profile_active_experts),
            "striped_layers": cls._prefill_profile_striped_layers,
            "wall_s": cls._prefill_profile_wall_s,
            "cross_broadcast_calls": (
                cls._prefill_profile_cross_broadcast_calls
            ),
            "cross_broadcast_bytes": (
                cls._prefill_profile_cross_broadcast_bytes
            ),
            "cross_source": cls._prefill_profile_cross_source,
            "cross_status_calls": cls._prefill_profile_cross_status_calls,
            "cross_status_failures": (
                cls._prefill_profile_cross_status_failures
            ),
            "broadcast_execution": cls._profile_span_stats(
                [start.elapsed_time(end) for start, end in broadcasts]
            ),
            "load_readiness_wait": cls._profile_span_stats(
                [start.elapsed_time(end) for start, end in loads]
            ),
            "moe_pre_gather": cls._profile_span_stats(boundary_ms(0, 1)),
            "moe_activation_gather": cls._profile_span_stats(
                boundary_ms(1, 2)
            ),
            "moe_profile_accounting": cls._profile_span_stats(
                boundary_ms(2, 3)
            ),
            "fence_stall": cls._profile_span_stats(boundary_ms(4, 5)),
            "grouped_execution": cls._profile_span_stats(boundary_ms(3, 4)),
            "reduce_scatter": cls._profile_span_stats(boundary_ms(6, 7)),
            "post_moe": cls._profile_span_stats(boundary_ms(7, 8)),
            "host_acquisition": cls._profile_span_stats(
                host_span_ms("acquisition_start_s", "acquisition_end_s")
            ),
            "host_launch_handoff": cls._profile_span_stats(
                host_span_ms("order_wait_begin_s", "order_wait_end_s")
            ),
            "host_timestamp_counts": {
                "ingress_records": len(cls._prefill_profile_host_records),
                "gate_open": sum(
                    record.gate_open_s is not None
                    for record in cls._prefill_profile_host_records
                ),
                "broadcast_enqueue": sum(
                    record.broadcast_enqueue_s is not None
                    for record in cls._prefill_profile_host_records
                ),
            },
        }
        snapshot.update({
            name: cls._profile_span_stats([
                start.elapsed_time(end)
                for start, end in cls._prefill_profile_named_spans[name]
            ])
            for name in cls._prefill_profile_span_names
        })
        snapshot["finite_checks"] = cls.prefill_finite_check_snapshot()
        return snapshot

    def __init__(
        self,
        *,
        layer_idx: int,
        buffer: StreamedSP8LayerBuffer,
        down_proj,
        norm,
        up_proj,
        chunk_rows: int = 2048,
        post_chunk_rows: int = 8192,
        collective_chunk_rows: int = 256,
        collective_stripe_threshold_rows: int = 32768,
    ):
        self.layer_idx = int(layer_idx)
        self.buffer = buffer
        self.down_proj = down_proj
        self.norm = norm
        self.up_proj = up_proj
        self.chunk_rows = int(chunk_rows)
        self.post_chunk_rows = int(post_chunk_rows)
        self._comm_stream = None
        self._ag_stream = None
        self._rs_stream = None
        self._shared_stream = None
        self._local_overlap_slots = None
        self._local_overlap_slot_spec = None
        self._local_pack_send_slots = None
        self._local_pack_send_slot_spec = None
        self._local_meta_unpack_slots = None
        self._local_meta_unpack_slot_spec = None
        self._local_nvls_rs_workspace = None
        self._local_nvls_rs_spec = None
        self._local_nvls_rs_unavailable = False
        self.collective_chunk_rows = int(collective_chunk_rows)
        if self.collective_chunk_rows <= 0:
            raise ValueError("collective_chunk_rows must be positive")
        self.collective_stripe_threshold_rows = int(
            collective_stripe_threshold_rows
        )
        if self.collective_stripe_threshold_rows <= 0:
            raise ValueError(
                "collective_stripe_threshold_rows must be positive"
            )

    @staticmethod
    def _can_pack_routes(shard, gate):
        return (
            callable(getattr(shard, "run_fused_prequantized", None))
            and getattr(gate, "moe_router_activation_func", None) == "sigmoid"
            and gate.moe_renormalize
            and gate.num_expert_group <= gate.topk_group
            and gate.top_k in (2, 4, 8, 16)
        )

    @staticmethod
    def _meta_wire_views(meta_wire, count, latent, k):
        # One contiguous block per metadata field per rank: [ids, weights, sf].
        # Local packing (1 rank) returns zero-copy contiguous views directly
        # backed by ``meta_wire``. Post-AG (tp ranks) copies only this compact
        # metadata (~6.3% of total wire bytes), leaving the FP8 latent zero-copy.
        widths = (4 * k, 4 * k, latent // 32)
        types = (torch.int32, torch.float32, torch.uint8)
        fields = meta_wire.view(-1, count * sum(widths)).split(
            [count * w for w in widths], dim=1
        )
        ids, weights, sf = (
            field.flatten().contiguous().view(dtype).view(-1, width // dtype.itemsize)
            for field, dtype, width in zip(fields, types, widths)
        )
        return sf, ids, weights

    @staticmethod
    def _wire_views(q_wire, meta_wire, count, latent, k):
        # ``q_wire`` is gathered contiguously as [tp * count, latent] uint8 and
        # reinterpreted as float8_e4m3fn with zero copy.
        q = q_wire.view(torch.float8_e4m3fn)
        sf, ids, weights = StreamedSP8MXFP4MoELayer._meta_wire_views(
            meta_wire, count, latent, k
        )
        return q, sf, ids, weights

    @staticmethod
    def _unpack_meta_wire_into(meta_wire, count, latent, k, sf_out, ids_out, weights_out):
        """Unpack rank-major meta_wire into preallocated contiguous (sf, ids, weights).

        Uses the 1-launch 128-bit streaming CUDA kernel when available on CUDA;
        otherwise falls back to zero-allocation in-place copies.
        """
        if meta_wire.is_cuda:
            try:
                from batchgen_kernels.attention.dsa.fast_topk_cuda import (
                    has_unpack_meta_wire,
                    unpack_meta_wire_cuda,
                )
            except ImportError as exc:
                logging.warning("CUDA unpack_meta_wire kernel unavailable: %s", exc)
                has_unpack_meta_wire = None
            if has_unpack_meta_wire is not None and has_unpack_meta_wire():
                unpack_meta_wire_cuda(meta_wire, count, sf_out, ids_out, weights_out)
                return sf_out, ids_out, weights_out
        widths = (4 * k, 4 * k, latent // 32)
        tp = ids_out.size(0) // count
        fields = meta_wire.view(tp, count * sum(widths)).split(
            [count * w for w in widths], dim=1
        )
        ids_out.view(torch.uint8).view(tp, -1).copy_(fields[0])
        weights_out.view(torch.uint8).view(tp, -1).copy_(fields[1])
        sf_out.view(tp, -1).copy_(fields[2])
        return sf_out, ids_out, weights_out

    def _pack_routes(
        self, x, gate, count, latent, front_weight, *,
        q_wire=None, meta_wire=None,
    ):
        valid = x.size(0)
        k = gate.top_k
        if q_wire is None:
            q_wire = x.new_empty((count, latent), dtype=torch.uint8)
        else:
            q_wire = q_wire[:count]
        if meta_wire is None:
            meta_wire = x.new_empty((count, 8 * k + latent // 32), dtype=torch.uint8)
        else:
            meta_wire = meta_wire[:count]
        q, sf, ids, weights = self._wire_views(q_wire, meta_wire, count, latent, k)
        if valid < count:
            q[valid:].zero_()
            sf[valid:].zero_()
            ids[valid:].fill_(-1)
            weights[valid:].zero_()
        if valid:
            front = torch.nn.functional.linear(x, front_weight)
            experts = gate.weight.size(0)
            gate_sigmoid_topk_mxfp8_bf16_cuda(
                front[:, :experts], gate.e_score_correction_bias,
                k=k, routed_scaling_factor=gate.routed_scaling_factor,
                topk_indices=ids[:valid], topk_weights=weights[:valid],
                latent_q_out=q[:valid], latent_sf_out=sf[:valid],
                latent_offset=experts,
            )
        return q_wire, meta_wire

    def _get_front_weight(self, gate):
        """Return contiguous [experts + latent, H] BF16 front projection weight.

        Reuses a pre-fused ``front_weight`` attribute when supplied on
        ``down_proj`` or ``gate``; otherwise populates one buffer-owned scratch
        slab in-place to avoid per-layer ``to(bfloat16)`` + ``torch.cat``
        allocator churn without retaining 92 separate weight copies.
        """
        experts = gate.weight.size(0)
        rows = experts + self.down_proj.weight.size(0)
        cols = self.down_proj.weight.size(1)
        dev = self.down_proj.weight.device
        for owner in (self.down_proj, gate):
            pre_fused = getattr(owner, "front_weight", None)
            if (
                isinstance(pre_fused, torch.Tensor)
                and pre_fused.shape == (rows, cols)
                and pre_fused.dtype == torch.bfloat16
                and pre_fused.device == dev
            ):
                return pre_fused
        scratch = getattr(self.buffer, "_front_weight_scratch", None)
        if (
            not isinstance(scratch, torch.Tensor)
            or scratch.shape != (rows, cols)
            or scratch.dtype != torch.bfloat16
            or scratch.device != dev
        ):
            scratch = torch.empty((rows, cols), dtype=torch.bfloat16, device=dev)
            if isinstance(self.buffer, StreamedSP8LayerBuffer):
                self.buffer._front_weight_scratch = scratch
        scratch[:experts].copy_(gate.weight)
        scratch[experts:].copy_(self.down_proj.weight)
        return scratch

    @staticmethod
    def _accepts_out_kwarg(fn) -> bool:
        target = getattr(fn, "side_effect", None)
        if callable(target):
            fn = target
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return "out" in params

    def _get_overlap_streams(self, device):
        if isinstance(self.buffer, StreamedSP8LayerBuffer):
            ag, rs = self.buffer.ensure_overlap_streams(device)
            self._ag_stream = ag
            self._rs_stream = rs
            self._comm_stream = ag
            return ag, rs
        if (
            self._ag_stream is None
            or self._rs_stream is None
            or getattr(self._ag_stream, "device", None) != device
            or getattr(self._rs_stream, "device", None) != device
        ):
            preset = getattr(self.buffer, "moe_comm_stream", None)
            if preset is not None and getattr(preset, "device", None) == device:
                ag = rs = preset
            else:
                ag = StreamedSP8LayerBuffer._new_high_priority_stream(device)
                rs = StreamedSP8LayerBuffer._new_high_priority_stream(device)
            self._ag_stream = ag
            self._rs_stream = rs
            self._comm_stream = ag
        return self._ag_stream, self._rs_stream

    @staticmethod
    def _balanced_stripe_plan(
        ntp: int, tp: int, chunk_rows: int, *, single_short_gather: bool = False
    ) -> tuple[int, int]:
        """Compute balanced ``(n_stripes, stripe_local)`` satisfying ``stripe_local * tp <= chunk_rows``."""
        max_local = chunk_rows // tp
        if max_local <= 0:
            raise ValueError("chunk_rows must fit at least one row per TP rank")
        if ntp <= 1:
            return 1, ntp
        min_stripes = math.ceil(ntp / max_local)
        if single_short_gather and min_stripes == 1:
            return 1, ntp
        n_stripes = max(2, min_stripes)
        stripe_local = math.ceil(ntp / n_stripes)
        return n_stripes, stripe_local

    def _get_nvls_rs_workspace(self, *, max_rows: int, tp: int, latent: int, dtype, device):
        if isinstance(self.buffer, StreamedSP8LayerBuffer):
            return self.buffer._get_nvls_rs_workspace(
                max_rows=max_rows, tp=tp, latent=latent, dtype=dtype, device=device
            )
        if self._local_nvls_rs_unavailable or int(tp) <= 1:
            return None
        dev = torch.device(device)
        spec = (int(tp), int(latent), dev)
        cached = self._local_nvls_rs_workspace
        if (
            cached is not None
            and not cached.is_closed
            and self._local_nvls_rs_spec == spec
            and cached.max_rows >= int(max_rows)
        ):
            return cached
        if dtype != torch.bfloat16:
            logging.getLogger(__name__).warning(
                "[STREAMED_SP8_NVLS_RS] Prefill NVLS reduce-scatter requires bfloat16 "
                "(got %s); falling back to FP32 dist.reduce_scatter_tensor",
                dtype,
            )
            self._local_nvls_rs_unavailable = True
            return None
        if cached is not None:
            cached.close()
            self._local_nvls_rs_workspace = None
            self._local_nvls_rs_spec = None
        try:
            from batchgen_kernels.moe.prefill_nvls_rs import (
                PrefillNvlsReduceScatterWorkspace,
            )

            ws = PrefillNvlsReduceScatterWorkspace(
                getattr(self.buffer, "tp_group", None),
                dev,
                int(max_rows),
                int(latent),
            )
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            logging.getLogger(__name__).warning(
                "[STREAMED_SP8_NVLS_RS] Prefill NVLS reduce-scatter unavailable (%s); "
                "falling back to FP32 dist.reduce_scatter_tensor",
                reason,
            )
            self._local_nvls_rs_unavailable = True
            self._local_nvls_rs_workspace = None
            self._local_nvls_rs_spec = None
            return None
        self._local_nvls_rs_workspace = ws
        self._local_nvls_rs_spec = spec
        return ws

    def _get_overlap_slots(
        self, *, count, tp, input_specs, latent, dtype, device, use_nvls_rs: bool = False
    ):
        if isinstance(self.buffer, StreamedSP8LayerBuffer):
            return self.buffer.get_overlap_slots(
                count=count, tp=tp, input_specs=input_specs,
                latent=latent, dtype=dtype, device=device,
                use_nvls_rs=use_nvls_rs,
            )
        key = (int(tp), tuple(input_specs), int(latent), dtype, device, bool(use_nvls_rs))
        if (
            self._local_overlap_slots is not None
            and self._local_overlap_slot_spec is not None
            and self._local_overlap_slot_spec[0] == key
            and self._local_overlap_slot_spec[1] >= int(count)
        ):
            return self._local_overlap_slots
        max_count = int(count)
        node_rows = max_count * int(tp)
        local_dtype = torch.bfloat16 if use_nvls_rs else torch.float32
        gather_slots = [
            (
                [
                    torch.empty((node_rows, *trailing), dtype=in_dtype, device=device)
                    for trailing, in_dtype in input_specs
                ],
                torch.empty((max_count, int(latent)), dtype=local_dtype, device=device),
            )
            for _ in range(3)
        ]
        combine_slots = (
            None
            if use_nvls_rs
            else [
                (
                    torch.empty((node_rows, int(latent)), dtype=dtype, device=device),
                    torch.empty((node_rows, int(latent)), dtype=torch.float32, device=device),
                )
                for _ in range(2)
            ]
        )
        self._local_overlap_slots = (gather_slots, combine_slots)
        self._local_overlap_slot_spec = (key, max_count)
        return self._local_overlap_slots

    def _get_shared_stream(self, device):
        if isinstance(self.buffer, StreamedSP8LayerBuffer):
            s = self.buffer.ensure_shared_stream(device)
            self._shared_stream = s
            return s
        if self._shared_stream is None or getattr(self._shared_stream, "device", None) != device:
            self._shared_stream = StreamedSP8LayerBuffer._new_normal_priority_stream(device)
        return self._shared_stream

    def _get_pack_send_slots(self, *, count, latent, k, device):
        if isinstance(self.buffer, StreamedSP8LayerBuffer):
            return self.buffer.get_pack_send_slots(
                count=count, latent=latent, k=k, device=device
            )
        meta_width = 8 * int(k) + int(latent) // 32
        key = (int(latent), meta_width, device)
        if (
            self._local_pack_send_slots is not None
            and self._local_pack_send_slot_spec is not None
            and self._local_pack_send_slot_spec[0] == key
            and self._local_pack_send_slot_spec[1] >= int(count)
        ):
            return self._local_pack_send_slots
        max_count = int(count)
        slots = [
            (
                torch.empty((max_count, int(latent)), dtype=torch.uint8, device=device),
                torch.empty((max_count, meta_width), dtype=torch.uint8, device=device),
            )
            for _ in range(3)
        ]
        self._local_pack_send_slots = slots
        self._local_pack_send_slot_spec = (key, max_count)
        return slots

    def _get_meta_unpack_slots(self, *, count, tp, latent, k, device):
        if isinstance(self.buffer, StreamedSP8LayerBuffer):
            return self.buffer.get_meta_unpack_slots(
                count=count, tp=tp, latent=latent, k=k, device=device
            )
        sf_cols = int(latent) // 32
        key = (int(tp), sf_cols, int(k), device)
        if (
            self._local_meta_unpack_slots is not None
            and self._local_meta_unpack_slot_spec is not None
            and self._local_meta_unpack_slot_spec[0] == key
            and self._local_meta_unpack_slot_spec[1] >= int(count)
        ):
            return self._local_meta_unpack_slots
        max_count = int(count)
        node_rows = max_count * int(tp)
        slots = [
            (
                torch.empty((node_rows, sf_cols), dtype=torch.uint8, device=device),
                torch.empty((node_rows, int(k)), dtype=torch.int32, device=device),
                torch.empty((node_rows, int(k)), dtype=torch.float32, device=device),
            )
            for _ in range(3)
        ]
        self._local_meta_unpack_slots = slots
        self._local_meta_unpack_slot_spec = (key, max_count)
        return slots

    def _up_into(self, y, dest, *, accumulate: bool = False):
        if isinstance(self.up_proj, torch.nn.Linear) and self.up_proj.bias is None:
            if accumulate:
                torch.addmm(dest, y, self.up_proj.weight.t(), out=dest)
            else:
                torch.mm(y, self.up_proj.weight.t(), out=dest)
        elif accumulate:
            dest.add_(self.up_proj(y))
        else:
            dest.copy_(self.up_proj(y))

    def _prepare_routes(self, x, gate, count, latent_size):
        """Route only real rows. Empty ranks still supply the same wire types."""
        valid, hidden = x.shape
        if valid:
            ids, weights = gate(x.reshape(valid, 1, hidden))[:2]
            ids = ids.reshape(valid, -1).to(torch.int32).contiguous()
            weights = weights.reshape(valid, -1).float().contiguous()
            latent = self.down_proj(x).contiguous()
            if valid == count:
                return latent, ids, weights
            top_k = ids.size(1)
        else:
            top_k = getattr(gate, "top_k", None) or self.buffer.moe_top_k
        padded = x.new_zeros((count, latent_size))
        indices = x.new_full((count, top_k), -1, dtype=torch.int32)
        scores = x.new_zeros((count, top_k), dtype=torch.float32)
        if valid:
            padded[:valid].copy_(latent)
            indices[:valid].copy_(ids)
            scores[:valid].copy_(weights)
        return padded, indices, scores

    def forward(
        self, x: torch.Tensor, gate, num_rows: int, *,
        local_rows_pad: Optional[int] = None,
        shared=None,
    ) -> torch.Tensor:
        """Run this rank's expert shard over the whole node's rows.

        ``x`` is this rank's contiguous slice of the node's replicated rows and
        ``num_rows`` is the node's row count before that split -- the caller
        knows it, and it is identical on all eight ranks, so it decides the
        padded ``ntp`` stride without an extra collective. For uneven DP
        inputs, pass the same maximum local row count on every EP rank.
        """
        if shared is not None and getattr(shared, "_tp_size", 1) != 1:
            raise ValueError("streamed shared accumulation requires a full-width expert")
        T, H = x.shape
        cls = type(self)
        profile = cls._prefill_profile_enabled
        buffer = self.buffer
        num_rows = int(num_rows)
        tp_size = buffer.tp_size
        ntp = (
            (num_rows + tp_size - 1) // tp_size
            if local_rows_pad is None else local_rows_pad
        )
        if not 0 <= T <= ntp:
            raise ValueError("local row count exceeds padded EP stride")
        if profile:
            cls._prefill_profile_forward_calls += 1
            cls._prefill_profile_input_rows += T
        # Every TP rank must load the layer and enter the ingress collectives,
        # including a rank that owns zero rows after the deterministic row
        # split. Returning before ``buffer.load`` lets the non-empty ranks enter
        # the cross-node broadcast alone and deadlocks the group on short or
        # imbalanced microbatches.
        load_marks = [] if profile else None
        if profile:
            _profile_mark(load_marks)
        shard = buffer.load(self.layer_idx)
        if profile:
            _profile_mark(load_marks)
            cls._prefill_profile_load_spans.append(tuple(load_marks))
        # Both transports start ingress at the earliest point, so the host and
        # ring-to-local acquisition of the next layer overlaps this one from
        # here. Hierarchical GDR holds only its cross-node collectives, until
        # the gate the serving branch opens once EVERY TP8 collective of this
        # layer has been issued, so every GPU still orders TP8 -> cross-node.
        buffer.begin_prefetch_next(self.layer_idx)
        # Only a group-wide empty stride permits skipping the collectives.
        if ntp == 0:
            # No reader of ``buffer.compute`` is enqueued at all, so the
            # assembly may proceed.  The cross-node gate is NOT opened here:
            # the serving branch opens it after the routed all-gather and the
            # shared-expert all-reduce, which this node still enters.
            buffer.allow_full_overwrite()
            return x.new_zeros((0, H))

        profile_start = time.perf_counter() if profile else None
        # E0 boundaries for THIS layer, recorded on the compute stream and
        # never waited on here.  Published as one record at the end, so a layer
        # that raises leaves no partial sequence behind.  A zero-row node
        # returned above and contributes no record at all.
        marks = [] if profile else None
        if profile:
            _profile_mark(marks)
        tp_group = buffer.tp_group
        expert_start = buffer.expert_start
        num_local = buffer.experts_per_rank
        helper = ResidentEPMXFP4MoELayer(
            self.layer_idx,
            shard,
            self.down_proj,
            self.norm,
            self.up_proj,
            world_size=1,
            expert_start=expert_start,
        )
        helper.compact_dispatch = True

        num_node_rows = tp_size * ntp
        threshold = self.collective_stripe_threshold_rows
        fused = getattr(shard, "run_fused", None)
        # The packed path uses the same ring for a single short gather.
        if (
            self._can_pack_routes(shard, gate)
            or num_node_rows > threshold
            or (fused is not None and num_node_rows == threshold)
        ):
            return self._forward_striped(
                x=x,
                gate=gate,
                num_rows=num_rows,
                ntp=ntp,
                helper=helper,
                shard=shard,
                marks=marks,
                profile=profile,
                profile_start=profile_start,
                shared=shared,
            )

        latent_size = shard.K_latent
        x_latent, topk_idx, topk_weight = self._prepare_routes(
            x, gate, ntp, latent_size
        )
        top_k = topk_idx.size(1)

        # --- node-local gather of the LATENT + routing (never the hidden) ---
        all_latent = x_latent.new_empty((num_node_rows, latent_size))
        all_idx = topk_idx.new_empty((num_node_rows, top_k))
        all_weight = topk_weight.new_empty((num_node_rows, top_k))
        if profile:
            _profile_mark(marks)
        dist.all_gather_into_tensor(all_latent, x_latent, group=tp_group)
        dist.all_gather_into_tensor(all_idx, topk_idx, group=tp_group)
        dist.all_gather_into_tensor(all_weight, topk_weight, group=tp_group)
        if profile:
            _profile_mark(marks)
            cls._prefill_profile_grouped_chunks += (
                num_node_rows + self.chunk_rows - 1
            ) // self.chunk_rows
            owned = (all_idx >= expert_start) & (
                all_idx < expert_start + num_local
            )
            cls._prefill_profile_routed_assignments += owned.sum()
            # Keep the profile fixed-shape and asynchronous. Boolean indexing
            # plus ``unique`` materializes a data-dependent CUDA shape and can
            # synchronize every layer. Map non-owned assignments to one
            # sentinel and scatter the owned IDs into a 113-entry bitmap.
            local_ids = all_idx - expert_start
            sentinel = torch.full_like(local_ids, num_local)
            safe_ids = torch.where(owned, local_ids, sentinel)
            active = torch.zeros(
                (num_local + 1,), dtype=torch.uint8, device=all_idx.device
            )
            active.scatter_(0, safe_ids.reshape(-1).to(torch.int64), 1)
            cls._prefill_profile_active_experts += active[:num_local].sum()
            cls._prefill_profile_node_routed_assignments += num_rows * top_k
            cls._prefill_profile_expert_shard_size = num_local
            # Start grouped timing after the asynchronous accounting kernels;
            # they are observability overhead, not grouped-MoE execution.
            _profile_mark(marks)

        # --- this rank's 112 experts over ALL node rows (non-owned -> -1) ---
        # Chunked on the independent token dimension only. 2048 rows keeps the
        # per-expert GEMMs wide enough to matter while bounding the padded
        # dispatch/intermediate/expert_out buffers; the 256-row bound in
        # ``compact_prefill_chunk_rows`` answers the resident-EP path's HBM
        # budget, where 896 experts stay materialized on every rank.
        combined = all_latent.new_empty(
            (num_node_rows, latent_size), dtype=torch.float32
        )
        packed_route_stats = (
            None
            if fused is not None
            else compact_dispatch_route_stats_by_chunk(
                all_idx,
                expert_start,
                num_local,
                self.chunk_rows,
            )
        )
        staged = None if fused is not None else cls.prefill_dequant_once(
            shard, x.device, profile)
        for chunk_index, start in enumerate(
            range(0, num_node_rows, self.chunk_rows)
        ):
            end = min(start + self.chunk_rows, num_node_rows)
            count = end - start
            expert_path_span = cls.begin_profile_span() if profile else None
            if fused is not None:
                # Shuffled store: the fused trtllm-gen FP4 runner does
                # dispatch + both GEMMs + weighted combine for this rank's
                # experts in one call (no weight dequant in the forward).
                combined[start:end].copy_(fused(
                    all_latent[start:end].contiguous(),
                    all_idx[start:end].contiguous(),
                    all_weight[start:end].contiguous(),
                ))
                if profile:
                    cls.end_profile_span(
                        "grouped_expert_path", expert_path_span)
                continue
            packed_max_rows, packed_capacity = packed_route_stats[chunk_index]
            if staged is not None:
                expert_out, topk_pos = staged.expert_path(
                    all_latent[start:end],
                    all_idx[start:end],
                    count,
                    expert_start,
                    packed_capacity=packed_capacity,
                )
            else:
                expert_out, topk_pos = helper._expert_path(
                    all_latent[start:end],
                    all_idx[start:end],
                    count,
                    packed_capacity=packed_capacity,
                    packed_max_rows=packed_max_rows,
                )
            if profile:
                cls.end_profile_span(
                    "grouped_expert_path", expert_path_span
                )
            combine_span = cls.begin_profile_span() if profile else None
            combined[start:end].copy_(
                helper._combine_fp32(
                    expert_out,
                    topk_pos,
                    all_weight[start:end],
                    count,
                    latent_size,
                    top_k,
                )
            )
            if profile:
                cls.end_profile_span("grouped_combine", combine_span)
        if profile:
            _profile_mark(marks)

        # --- node-local SUM of the eight disjoint FP32 partials, scattered ---
        # back to each rank's own padded row block. Summing in FP32 before the
        # single bf16 downcast matches the resident-EP reduction exactly.
        # No cross-node call has been issued yet: E1 showed that opening the
        # gate here only moved the peers' payload wait into THIS reduce-scatter
        # under ``NCCL_LAUNCH_ORDER_IMPLICIT=1``. Every TP8 collective of the
        # layer now runs first and the gate opens after the serving branch's
        # routed all-gather and shared-expert all-reduce.
        if profile:
            # Kept as boundary 5 so the nine-mark layout and the snapshot keys
            # are unchanged. It no longer straddles a launch handoff, so the
            # legacy ``fence_stall`` span is intentionally near zero.
            _profile_mark(marks)
        local_latent = combined.new_empty((ntp, latent_size))
        if profile:
            _profile_mark(marks)
        dist.reduce_scatter_tensor(
            local_latent, combined, op=dist.ReduceOp.SUM, group=tp_group
        )
        if profile:
            _profile_mark(marks)
        # Every kernel and node-local collective that reads ``buffer.compute``
        # has now been enqueued, so the prefetch started above may assemble the
        # next layer into it.  Nothing below touches expert weights.
        buffer.allow_full_overwrite()

        output = x.new_empty((T, H))
        for start in range(0, T, self.post_chunk_rows):
            end = min(start + self.post_chunk_rows, T)
            y = local_latent[start:end].to(torch.bfloat16)
            if self.norm is not None:
                y = self.norm(y)
            self._up_into(y, output[start:end])
        if profile:
            _profile_mark(marks)
            cls._prefill_profile_layer_marks.append(tuple(marks))
            cls._prefill_profile_wall_s += (
                time.perf_counter() - profile_start
            )
        self._finish_shared(shared, x, output, profile)
        return output

    @classmethod
    def _finish_shared(cls, shared, x, output, profile):
        if shared is not None and x.size(0):
            span = cls.begin_profile_span() if profile else None
            shared.forward_into(x, output, accumulate=True)
            if profile:
                cls.end_profile_span("shared_expert", span)

    def _overlap_fused(self, x, gate, ntp, shard, output, layer_active, shared=None):
        """Dual-stream persistent-ring stripe pipeline overlapping AG and RS with fused GEMM.

        ``ag_stream`` (priority=-1) runs AG(i+1) while ``rs_stream`` (priority=-1)
        runs cast(i-1) + RS(i-1) and ``compute`` runs GEMM(i). Separate AG and RS
        streams decouple AG(i+1) from cast(i-1)/gemm_done(i-1), while persistent
        buffer-owned gather[3] + combine[2] slots eliminate per-layer allocation
        churn and supply ``out=`` directly to the fused MoE runner.
        """
        compute = torch.cuda.current_stream(x.device)
        ag_stream, rs_stream = self._get_overlap_streams(x.device)
        group = self.buffer.tp_group
        tp = self.buffer.tp_size
        cls = type(self)
        profile = layer_active is not None
        packed = self._can_pack_routes(shard, gate)
        single_short_gather = (
            packed and ntp * tp < self.collective_stripe_threshold_rows
        )
        if packed:
            front_weight = self._get_front_weight(gate) if x.size(0) else None
        n_stripes, stripe_local = self._balanced_stripe_plan(
            ntp, tp, self.chunk_rows, single_short_gather=single_short_gather
        )
        run_fn = shard.run_fused_prequantized if packed else shard.run_fused
        run_accepts_out = self._accepts_out_kwarg(run_fn)
        native_pack = (
            packed
            and "_pack_routes" not in self.__dict__
            and "_wire_views" not in self.__dict__
        )
        pack_send_slots = None
        meta_unpack_slots = None
        if native_pack:
            pack_send_slots = self._get_pack_send_slots(
                count=stripe_local, latent=shard.K_latent, k=gate.top_k, device=x.device
            )
            meta_unpack_slots = self._get_meta_unpack_slots(
                count=stripe_local, tp=tp, latent=shard.K_latent, k=gate.top_k, device=x.device
            )
        gather_slots = None
        combine_slots = None
        nvls_ws = None

        def _enqueue_gather(idx):
            nonlocal gather_slots, combine_slots, nvls_ws
            start = idx * stripe_local
            count = min(stripe_local, ntp - start)
            rows = x[start:start + count]
            slot = idx % 3
            if packed:
                if native_pack:
                    sq_buf, sm_buf = pack_send_slots[slot]
                    inputs = self._pack_routes(
                        rows, gate, count, shard.K_latent, front_weight,
                        q_wire=sq_buf, meta_wire=sm_buf,
                    )
                else:
                    inputs = self._pack_routes(rows, gate, count, shard.K_latent, front_weight)
            else:
                inputs = self._prepare_routes(rows, gate, count, shard.K_latent)
            if gather_slots is None:
                input_specs = tuple((tuple(src.shape[1:]), src.dtype) for src in inputs)
                nvls_max_rows = (self.chunk_rows // tp) * tp
                nvls_ws = self._get_nvls_rs_workspace(
                    max_rows=max(stripe_local * tp, nvls_max_rows),
                    tp=tp,
                    latent=shard.K_latent,
                    dtype=x.dtype,
                    device=x.device,
                )
                gather_slots, combine_slots = self._get_overlap_slots(
                    count=stripe_local,
                    tp=tp,
                    input_specs=input_specs,
                    latent=shard.K_latent,
                    dtype=x.dtype,
                    device=x.device,
                    use_nvls_rs=nvls_ws is not None,
                )
            # On reuse (idx >= 3 or next layer), this event is recorded on
            # ``compute`` after _drain_post(idx-3) waited on scatter_done(idx-3)
            # and after GEMM(idx-3) finished reading gather_slots[idx%3].
            prep_done = compute.record_event()
            buffers, local_buf = gather_slots[slot]
            unpacked_meta = None
            with torch.cuda.stream(ag_stream):
                ag_stream.wait_event(prep_done)
                gathered = []
                for src, buf in zip(inputs, buffers):
                    src.record_stream(ag_stream)
                    dst = buf[:count * tp]
                    dist.all_gather_into_tensor(dst, src, group=group)
                    dst.record_stream(compute)
                    gathered.append(dst)
                if native_pack:
                    # Unpack compact meta_wire into persistent slot buffers on
                    # ag_stream while compute runs GEMM(idx-1), eliminating 3x
                    # .contiguous() copies and allocations on compute stream.
                    sf_buf, ids_buf, w_buf = meta_unpack_slots[slot]
                    n_global = count * tp
                    sf_u, ids_u, w_u = self._unpack_meta_wire_into(
                        gathered[1], count, shard.K_latent, gate.top_k,
                        sf_buf[:n_global], ids_buf[:n_global], w_buf[:n_global],
                    )
                    sf_u.record_stream(compute)
                    ids_u.record_stream(compute)
                    w_u.record_stream(compute)
                    unpacked_meta = (sf_u, ids_u, w_u)
                gather_done = ag_stream.record_event()
            return start, count, gathered, unpacked_meta, local_buf[:count], gather_done

        # DP8 weight adoption binds the fused slab before prefill. Validate it
        # once here so a missing slab cannot allocate inside the stripe loop.
        async_shared = (
            shared is not None
            and x.size(0) > 0
            and self.up_proj is not None
            and hasattr(shared, "down_proj")
        )
        bounds = iter(())
        if shared is not None and x.size(0):
            if x.is_cuda and shared.config.hidden_act == "situ":
                shared._fused_gate_up_weight()
            bounds = shared._ffn_tile_bounds(x.size(0))

        shared_tile_events = []
        shared_waited = []
        tile = None
        act = None
        if not async_shared:
            tile = next(bounds, None)

        def _prepare_next():
            nonlocal act
            if tile is not None:
                span = cls.begin_profile_span() if profile else None
                lo, hi = tile
                act = shared._prepare_shared_tile(x[lo:hi])
                if profile:
                    cls.end_profile_span("shared_expert", span)

        def _launch_async_shared():
            # Dedicated normal-priority (priority=0, C8-safe) shared_stream writes
            # shared(x) directly into ``output`` (which never aliases ``x`` and is
            # untouched by RS), overlapping with routed AG / GEMM / RS / DP8-skew.
            shared_stream = self._get_shared_stream(x.device)
            input_ready = compute.record_event()
            down_proj = shared.down_proj
            down_linear = isinstance(down_proj, torch.nn.Linear) and down_proj.bias is None
            with torch.cuda.stream(shared_stream):
                shared_stream.wait_event(input_ready)
                x.record_stream(shared_stream)
                output.record_stream(shared_stream)
                span = cls.begin_profile_span() if profile else None
                for lo, hi in bounds:
                    tile_act = shared._prepare_shared_tile(x[lo:hi])
                    dest = output[lo:hi]
                    if down_linear:
                        torch.mm(tile_act, down_proj.weight.t(), out=dest)
                    else:
                        dest.copy_(down_proj(tile_act))
                    del tile_act
                    shared_tile_events.append((lo, hi, shared_stream.record_event()))
                    shared_waited.append(False)
                if profile:
                    cls.end_profile_span("shared_expert", span)

        def _wait_shared_range(start_row, end_row):
            for i, (t_lo, t_hi, ev) in enumerate(shared_tile_events):
                if not shared_waited[i] and t_lo < end_row and t_hi > start_row:
                    compute.wait_event(ev)
                    shared_waited[i] = True

        def _drain_post(start, local, scatter_done):
            nonlocal tile, act
            compute.wait_event(scatter_done)
            end = min(start + local.size(0), x.size(0))
            if async_shared and start < end:
                _wait_shared_range(start, end)
            for lo in range(start, end, self.post_chunk_rows):
                hi = min(end, lo + self.post_chunk_rows)
                rows = local[lo - start:hi - start]
                if self.norm is not None and rows.is_cuda and rows.dtype == torch.float32:
                    y = self.norm.cast_rmsnorm_bf16(rows)
                else:
                    y = rows if rows.dtype == torch.bfloat16 else rows.to(torch.bfloat16)
                    if self.norm is not None:
                        y = self.norm(y)
                if async_shared:
                    self._up_into(y, output[lo:hi], accumulate=True)
                else:
                    self._up_into(y, output[lo:hi])

            if not async_shared:
                # A shared tile can span several stripes. Release it before
                # preparing the next one while the following RS is in flight.
                while tile is not None and tile[1] <= end:
                    lo, hi = tile
                    span = cls.begin_profile_span() if profile else None
                    shared._accumulate_shared_tile(act, output[lo:hi])
                    act = None
                    if profile:
                        cls.end_profile_span("shared_expert", span)
                    tile = next(bounds, None)
                    _prepare_next()

        cur_slot = _enqueue_gather(0)
        if async_shared:
            _launch_async_shared()
        else:
            _prepare_next()
        prev_rs = None
        for idx in range(n_stripes):
            start, count, gathered, unpacked_meta, local, gather_done = cur_slot
            if idx + 1 < n_stripes:
                cur_slot = _enqueue_gather(idx + 1)

            compute.wait_event(gather_done)
            if packed:
                if unpacked_meta is not None:
                    latent = gathered[0].view(torch.float8_e4m3fn)
                    sf, ids, weights = unpacked_meta
                else:
                    latent, sf, ids, weights = self._wire_views(
                        gathered[0], gathered[1], count, shard.K_latent, gate.top_k
                    )
            else:
                latent, ids, weights = gathered
            if profile:
                first = self.buffer.expert_start
                n = self.buffer.experts_per_rank
                owned = (ids >= first) & (ids < first + n)
                cls._prefill_profile_routed_assignments += owned.sum()
                safe = torch.where(owned, ids - first, n)
                layer_active.scatter_(0, safe.flatten().long(), 1)
                span = cls.begin_profile_span()

            # 2-slot double-buffered combine ring: for idx>=2, compute already
            # waited on scatter_done(idx-2) during _drain_post at the end of
            # idx-1, so slot idx%2 is free on all ranks.
            slot_idx = idx % 2
            stripe_global = count * tp
            if nvls_ws is not None:
                combined_out = nvls_ws.get_slot(slot_idx, stripe_global)
                combined_fp32 = None
            else:
                combined_bf16_buf, combined_fp32_buf = combine_slots[slot_idx]
                combined_out = combined_bf16_buf[:stripe_global]
                combined_fp32 = combined_fp32_buf[:stripe_global]

            if packed:
                if run_accepts_out:
                    combined = shard.run_fused_prequantized(
                        latent, sf, ids, weights, out=combined_out
                    )
                else:
                    combined = shard.run_fused_prequantized(
                        latent, sf, ids, weights
                    )
            else:
                if run_accepts_out:
                    combined = shard.run_fused(
                        latent, ids, weights, out=combined_out
                    )
                else:
                    combined = shard.run_fused(latent, ids, weights)
            if idx + 1 == n_stripes:
                self.buffer.allow_full_overwrite()
            gemm_done = compute.record_event()
            if profile:
                cls._prefill_profile_grouped_chunks += 1
                cls.end_profile_span("grouped_expert_path", span)

            rs_in = None
            with torch.cuda.stream(rs_stream):
                rs_stream.wait_event(gemm_done)
                if nvls_ws is not None:
                    if combined is not combined_out:
                        combined.record_stream(rs_stream)
                        combined_out.copy_(combined)
                    nvls_ws.reduce_scatter(slot_idx, stripe_global, local)
                else:
                    if combined is not combined_out:
                        combined.record_stream(rs_stream)
                    if combined.dtype != torch.float32:
                        combined_fp32.copy_(combined)
                        rs_in = combined_fp32
                    else:
                        rs_in = combined
                    dist.reduce_scatter_tensor(
                        local, rs_in, op=dist.ReduceOp.SUM, group=group
                    )
                local.record_stream(compute)
                scatter_done = rs_stream.record_event()

            if prev_rs is not None:
                _drain_post(*prev_rs)
            prev_rs = (start, local, scatter_done)
            del combined, rs_in
        if prev_rs is not None:
            _drain_post(*prev_rs)
        if async_shared:
            for i, (_, _, ev) in enumerate(shared_tile_events):
                if not shared_waited[i]:
                    compute.wait_event(ev)
                    shared_waited[i] = True
        return ids.size(1)

    def _forward_striped(
        self,
        *,
        x,
        gate,
        num_rows,
        ntp,
        helper,
        shard,
        marks,
        profile,
        profile_start,
        shared=None,
    ):
        """Gather rank-major stripes and scatter disjoint expert sums."""
        T, H = x.shape
        cls = type(self)
        buffer = self.buffer
        tp_size = buffer.tp_size
        num_local = buffer.experts_per_rank
        stripe_rows = min(
            int(getattr(self, "collective_chunk_rows", 256)),
            max(1, self.chunk_rows // tp_size),
        )

        output = x.new_empty((T, H))
        if profile:
            cls._prefill_profile_striped_layers += 1
        layer_active = (
            torch.zeros(
                (num_local + 1,), dtype=torch.uint8, device=x.device
            )
            if profile
            else None
        )
        if profile:
            # The striped path interleaves gather, grouped compute and
            # reduce-scatter. Boundary 1 starts that fused body; the remaining
            # legacy boundaries are filled at its end below rather than
            # mislabelling one stripe as a whole-layer phase.
            _profile_mark(marks)

        if getattr(shard, "run_fused", None) is not None:
            top_k = self._overlap_fused(
                x, gate, ntp, shard, output, layer_active, shared
            )
        else:
            top_k = self._serial_stripes(
                x, gate, ntp, helper, shard, output, layer_active, stripe_rows
            )
            self._finish_shared(shared, x, output, profile)

        if profile:
            cls._prefill_profile_active_experts += layer_active[:num_local].sum()
            cls._prefill_profile_node_routed_assignments += num_rows * top_k
            cls._prefill_profile_expert_shard_size = num_local
            # Keep the existing fixed nine-event record shape. Named
            # per-stripe grouped spans remain phase-accurate; the legacy
            # boundaries 1--7 delimit the fused striped body as a whole.
            while len(marks) < 8:
                _profile_mark(marks)
            _profile_mark(marks)
            cls._prefill_profile_layer_marks.append(tuple(marks))
            cls._prefill_profile_wall_s += (
                time.perf_counter() - profile_start
            )
        return output

    def _serial_stripes(
        self, x, gate, ntp, helper, shard, output, layer_active, stripe_rows
    ):
        cls = type(self)
        buffer = self.buffer
        tp_size, tp_group = buffer.tp_size, buffer.tp_group
        expert_start, num_local = buffer.expert_start, buffer.experts_per_rank
        latent_size = shard.K_latent
        T = x.size(0)
        profile = layer_active is not None
        staged = cls.prefill_dequant_once(shard, x.device, profile)
        for local_start in range(0, ntp, stripe_rows):
            local_end = min(local_start + stripe_rows, ntp)
            count = local_end - local_start
            valid_end = min(local_end, T)
            valid_count = max(0, valid_end - local_start)

            x_latent, topk_idx, topk_weight = self._prepare_routes(
                x[local_start:valid_end], gate, count, latent_size
            )
            top_k = topk_idx.size(1)
            num_stripe_rows = tp_size * count
            all_latent = x_latent.new_empty(
                (num_stripe_rows, latent_size)
            )
            all_idx = topk_idx.new_empty((num_stripe_rows, top_k))
            all_weight = topk_weight.new_empty(
                (num_stripe_rows, top_k)
            )
            dist.all_gather_into_tensor(
                all_latent, x_latent, group=tp_group
            )
            dist.all_gather_into_tensor(all_idx, topk_idx, group=tp_group)
            dist.all_gather_into_tensor(
                all_weight, topk_weight, group=tp_group
            )

            owned = (all_idx >= expert_start) & (
                all_idx < expert_start + num_local
            )
            if profile:
                cls._prefill_profile_grouped_chunks += 1
                cls._prefill_profile_routed_assignments += owned.sum()
                local_ids = all_idx - expert_start
                sentinel = torch.full_like(local_ids, num_local)
                safe_ids = torch.where(owned, local_ids, sentinel)
                layer_active.scatter_(
                    0, safe_ids.reshape(-1).to(torch.int64), 1
                )

            expert_path_span = cls.begin_profile_span() if profile else None
            packed_max_rows, packed_capacity = (
                compact_dispatch_route_stats_by_chunk(
                    all_idx,
                    expert_start,
                    num_local,
                    num_stripe_rows,
                )[0]
            )
            if staged is not None:
                expert_out, topk_pos = staged.expert_path(
                    all_latent,
                    all_idx,
                    num_stripe_rows,
                    expert_start,
                    packed_capacity=packed_capacity,
                )
            else:
                expert_out, topk_pos = helper._expert_path(
                    all_latent,
                    all_idx,
                    num_stripe_rows,
                    packed_capacity=packed_capacity,
                    packed_max_rows=packed_max_rows,
                )
            if profile:
                cls.end_profile_span(
                    "grouped_expert_path", expert_path_span
                )
            combine_span = cls.begin_profile_span() if profile else None
            combined = helper._combine_fp32(
                expert_out,
                topk_pos,
                all_weight,
                num_stripe_rows,
                latent_size,
                top_k,
            )
            if profile:
                cls.end_profile_span("grouped_combine", combine_span)
            local_latent = combined.new_empty((count, latent_size))
            dist.reduce_scatter_tensor(
                local_latent,
                combined,
                op=dist.ReduceOp.SUM,
                group=tp_group,
            )
            if local_end == ntp:
                # No later stripe reads the expert shard. Match the wide
                # path's handoff point: release compute-buffer assembly before
                # the post-combine norm/up projection, which does not touch
                # routed-expert weights.
                buffer.allow_full_overwrite()
            if valid_count:
                y = local_latent[:valid_count].to(torch.bfloat16)
                if self.norm is not None:
                    y = self.norm(y)
                self._up_into(y, output[local_start:valid_end])
                del y

            # Drop each stripe before allocating the next one. This is the
            # memory contract of the path, not cosmetic lifetime management.
            del (
                topk_idx,
                topk_weight,
                x_latent,
                all_latent,
                all_idx,
                all_weight,
                owned,
                combined,
                local_latent,
            )
            del expert_out, topk_pos
            if profile:
                del local_ids, sentinel, safe_ids
        return top_k
