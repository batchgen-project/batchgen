# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #

"""Device-side materialization of the trtllm-gen shuffled MXFP4 expert layout
from the RAW (checkpoint-native) expert store, batched over the experts of one
layer.

Per rank r of tp_size (EP: r = 0, tp_size = 1), with N = intermediate size,
K = latent size, n = N // tp_size and lo = r * n, the raw host containers of
one expert map to the kernel operands as:

- g1 packed [2n, K/2] = cat(w3[lo:lo+n], w1[lo:lo+n]) (up rows first), scales
  [2n, K/32] likewise;
- g2 = the stored w2 rows [lo/2:(lo+n)/2] of [N/2, K], transposed to the
  kernel orientation [K, n/2]; scales rows [lo/32:(lo+n)/32] of [N/32, K]
  transposed to [K, n/32].

The output is byte-identical to ``expert_store_shuffle._shuffle_one_expert``
for the same rank slice (same flashinfer permutes, epilogue tile 128, gated
activation, num_elts_per_sf=16 for scales). No dequant, no marlin.

TP slices from the EP-shuffled store
------------------------------------
The host store always holds the EP (tp_size 1) shuffled layout. A TP rank's
shuffled operands are a fixed byte gather of that layout: every step of
``materialize_trtllm_shuffled`` only moves bytes, so running it on
position-encoded synthetic inputs (each raw byte position split into uint8
planes, one plane per batch "expert") yields the exact map
out_pos -> raw_pos of every output operand. With the EP map inverted,
``tp_out[j] = ep_layout[inv_ep[raw_pos_tp[j]]]`` addresses the EP layout
directly; ``tp_from_ep_gather_maps`` caches that index per (device, N, K,
rank, size) together with the EP byte window covering it.
"""

from dataclasses import dataclass
from functools import lru_cache

import torch

EPILOGUE_TILE_M = 128
SCALE_ELTS_PER_SF = 16

# Shard operand order shared by the materialize outputs, the EP byte spaces
# and the gather maps.
OPERANDS = ("g1_packed", "g1_scale", "g2_packed", "g2_scale")
# A TP rank's covering EP window may hold at most this many bytes per needed
# byte; beyond it the slice is no longer local in the EP layout.
WINDOW_LOCALITY_LIMIT = 2

_TP_FROM_EP_MAPS: dict = {}


def raw_rank_row_ranges(N, tp_rank, tp_size):
    """Half-open host row ranges of one rank's slice in the raw containers:
    ``{"g1": (lo, hi), "w2_packed": (lo/2, hi/2), "w2_scale": (lo/32, hi/32)}``
    where ``g1`` indexes the w1/w3 packed and scale rows."""
    N = int(N)
    tp_rank = int(tp_rank)
    tp_size = int(tp_size)
    if tp_size < 1 or not 0 <= tp_rank < tp_size:
        raise ValueError(f"invalid tp slice rank={tp_rank} size={tp_size}")
    if N % tp_size != 0 or (N // tp_size) % 64 != 0:
        raise ValueError(
            f"N={N} not divisible into 64-aligned slices by tp_size={tp_size}")
    n = N // tp_size
    lo = tp_rank * n
    hi = lo + n
    return {
        "g1": (lo, hi),
        "w2_packed": (lo // 2, hi // 2),
        "w2_scale": (lo // 32, hi // 32),
    }


def _store_geometry(expert_sources, caller):
    """(E, N, K) of one layer's uint8 expert containers, validating that
    every expert has the native container shapes (the shuffled store keeps
    names, shapes and byte counts)."""
    E = len(expert_sources)
    if E == 0:
        raise ValueError(f"{caller}: no experts")
    w1p0, _ = expert_sources[0]["w1"]
    if w1p0.dtype != torch.uint8:
        raise ValueError(
            f"expert store expects uint8 containers, got {w1p0.dtype}")
    N = int(w1p0.shape[0])
    K = int(w1p0.shape[1]) * 2
    for i, src in enumerate(expert_sources):
        w1_packed, w1_scale = src["w1"]
        w3_packed, w3_scale = src["w3"]
        w2_packed, w2_scale = src["w2"]
        if (tuple(w1_packed.shape) != (N, K // 2)
                or tuple(w3_packed.shape) != (N, K // 2)
                or tuple(w1_scale.shape) != (N, K // 32)
                or tuple(w3_scale.shape) != (N, K // 32)
                or tuple(w2_packed.shape) != (N // 2, K)
                or tuple(w2_scale.shape) != (N // 32, K)):
            raise ValueError(
                f"expert {i}: container shapes do not match the native "
                f"layout for N={N}, K={K}")
    return E, N, K


def gather_raw_layer(expert_sources, device, tp_rank, tp_size):
    """H2D one layer's raw rank slices into four batched device tensors:
    (g1_up_gate_packed [E, 2n, K/2], g1_scale [E, 2n, K/32],
    w2_packed [E, n/2, K], w2_scale [E, n/32, K]), all uint8.

    Allocations are per call (one layer). A cross-layer arena would keep
    every layer's staging alive behind one allocation."""
    E, N, K = _store_geometry(expert_sources, "gather_raw_layer")
    ranges = raw_rank_row_ranges(N, tp_rank, tp_size)
    lo, hi = ranges["g1"]
    p_lo, p_hi = ranges["w2_packed"]
    s_lo, s_hi = ranges["w2_scale"]
    n = hi - lo

    g1p = torch.empty(E, 2 * n, K // 2, dtype=torch.uint8, device=device)
    g1s = torch.empty(E, 2 * n, K // 32, dtype=torch.uint8, device=device)
    w2p = torch.empty(E, n // 2, K, dtype=torch.uint8, device=device)
    w2s = torch.empty(E, n // 32, K, dtype=torch.uint8, device=device)
    for i, src in enumerate(expert_sources):
        w1_packed, w1_scale = src["w1"]
        w3_packed, w3_scale = src["w3"]
        w2_packed, w2_scale = src["w2"]
        g1p[i, :n].copy_(w3_packed[lo:hi], non_blocking=True)
        g1p[i, n:].copy_(w1_packed[lo:hi], non_blocking=True)
        g1s[i, :n].copy_(w3_scale[lo:hi], non_blocking=True)
        g1s[i, n:].copy_(w1_scale[lo:hi], non_blocking=True)
        w2p[i].copy_(w2_packed[p_lo:p_hi], non_blocking=True)
        w2s[i].copy_(w2_scale[s_lo:s_hi], non_blocking=True)
    return g1p, g1s, w2p, w2s


def materialize_trtllm_shuffled(g1_up_gate_packed, g1_scale, w2_packed,
                                w2_scale, permute_cache):
    """Raw device rank slices of E experts -> trtllm-gen shuffled operands.

    Inputs (uint8, on one device): ``g1_up_gate_packed`` [E, 2n, K/2] (w3 rows
    then w1 rows), ``g1_scale`` [E, 2n, K/32], ``w2_packed`` [E, n/2, K],
    ``w2_scale`` [E, n/32, K]. Returns ``(g1_w [E, 2n, K/2],
    g1_s [E, 2n*K/32], g2_w [E, K, n/2], g2_s [E, K*n/32])``.
    """
    from flashinfer.fused_moe.core import (
        _maybe_get_cached_w3_w1_permute_indices,
        get_w2_permute_indices_with_cache,
    )
    from flashinfer.quantization.fp4_quantization import block_scale_interleave

    for name, t in (("g1_up_gate_packed", g1_up_gate_packed),
                    ("g1_scale", g1_scale), ("w2_packed", w2_packed),
                    ("w2_scale", w2_scale)):
        if t.dtype != torch.uint8 or t.dim() != 3:
            raise ValueError(
                f"{name} must be a 3-D uint8 tensor, got {t.dtype} "
                f"{tuple(t.shape)}")
    E, two_n, half_k = (int(v) for v in g1_up_gate_packed.shape)
    n = two_n // 2
    K = half_k * 2
    expected = {
        "g1_scale": (E, two_n, K // 32),
        "w2_packed": (E, n // 2, K),
        "w2_scale": (E, n // 32, K),
    }
    for name, t in (("g1_scale", g1_scale), ("w2_packed", w2_packed),
                    ("w2_scale", w2_scale)):
        if tuple(t.shape) != expected[name]:
            raise ValueError(
                f"{name} shape {tuple(t.shape)} != {expected[name]} implied "
                f"by g1_up_gate_packed {tuple(g1_up_gate_packed.shape)}")
    device = g1_up_gate_packed.device

    g2p = w2_packed.transpose(1, 2).contiguous()       # [E, K, n/2]
    g2s = w2_scale.transpose(1, 2).contiguous()        # [E, K, n/32]

    # The permutes depend only on the per-expert shape: derive them from
    # expert 0 and apply them to the whole batch along the row dim.
    p1 = _maybe_get_cached_w3_w1_permute_indices(
        permute_cache, g1_up_gate_packed[0], EPILOGUE_TILE_M,
        is_gated_act_gemm=True).to(device)
    p1_sf = _maybe_get_cached_w3_w1_permute_indices(
        permute_cache, g1_scale[0], EPILOGUE_TILE_M,
        num_elts_per_sf=SCALE_ELTS_PER_SF, is_gated_act_gemm=True).to(device)
    p2 = get_w2_permute_indices_with_cache(
        permute_cache, g2p[0], EPILOGUE_TILE_M,
        is_gated_act_gemm=True).to(device)
    p2_sf = get_w2_permute_indices_with_cache(
        permute_cache, g2s[0], EPILOGUE_TILE_M,
        num_elts_per_sf=SCALE_ELTS_PER_SF, is_gated_act_gemm=True).to(device)

    g1_w = g1_up_gate_packed.index_select(1, p1)
    g1_s = block_scale_interleave(
        g1_scale.index_select(1, p1_sf).contiguous()).reshape(E, -1)
    g2_w = g2p.index_select(1, p2)
    g2_s = block_scale_interleave(
        g2s.index_select(1, p2_sf).contiguous()).reshape(E, -1)

    if g1_s.shape[1] != two_n * (K // 32) or g2_s.shape[1] != K * (n // 32):
        raise RuntimeError(
            f"block_scale_interleave padded the scales (g1 {g1_s.shape[1]}, "
            f"g2 {g2_s.shape[1]}); the expert layout assumes unpadded "
            f"{two_n}x{K // 32} and {K}x{n // 32} blocks")
    return g1_w, g1_s, g2_w, g2_s


# ------------------------------------------------- byte position tracing --

def num_position_planes(max_pos):
    """Number of uint8 planes needed to encode positions in [0, max_pos]."""
    max_pos = int(max_pos)
    if max_pos < 0:
        raise ValueError(f"negative max position {max_pos}")
    planes = 1
    while max_pos >> (8 * planes):
        planes += 1
    return planes


def encode_positions(pos, num_planes):
    """int64 positions [...] -> uint8 planes [num_planes, ...]; plane b holds
    byte b of each position."""
    out = torch.empty((int(num_planes),) + tuple(pos.shape),
                      dtype=torch.uint8, device=pos.device)
    for b in range(int(num_planes)):
        out[b] = ((pos >> (8 * b)) & 0xFF).to(torch.uint8)
    return out


def decode_positions(planes):
    """uint8 planes [P, ...] -> int64 positions [...] (inverse of
    ``encode_positions``)."""
    out = torch.zeros(planes.shape[1:], dtype=torch.int64,
                      device=planes.device)
    for b in range(int(planes.shape[0])):
        out |= planes[b].to(torch.int64) << (8 * b)
    return out


def trace_byte_sources(transform, positions):
    """Source position of every output byte of a pure byte-moving transform.

    ``positions`` are int64 tensors in the transform's per-expert input
    shapes. ``transform(*inputs)`` takes the matching uint8 tensors batched
    along a new dim 0 and returns batched uint8 outputs. Each position is
    encoded into planes along that batch dim, so the transform must treat
    the batch entries independently and must not synthesize bytes (a padded
    zero would decode as position 0). Returns one flat int64 tensor per
    output: out_pos -> input position."""
    max_pos = max(int(p.max()) for p in positions)
    if min(int(p.min()) for p in positions) < 0:
        raise ValueError("trace_byte_sources: negative input position")
    num_planes = num_position_planes(max_pos)
    planes = [encode_positions(p, num_planes) for p in positions]
    outs = transform(*planes)
    del planes
    return tuple(decode_positions(o.reshape(num_planes, -1)) for o in outs)


def compose_into_ep(ep_src, tp_src, name):
    """Index into the EP layout of every TP output byte.

    ``ep_src[k]`` is the raw position of EP layout byte k (must be a
    permutation of the raw space); ``tp_src[j]`` is the raw position of TP
    output byte j. Returns ``inv_ep[tp_src]`` so that
    ``tp_out = ep_layout[result]``."""
    total = int(ep_src.numel())
    if int(ep_src.min()) < 0 or int(ep_src.max()) >= total:
        raise RuntimeError(
            f"{name}: EP byte map leaves the raw space [0, {total})")
    inv = torch.full((total,), -1, dtype=torch.int64, device=ep_src.device)
    inv[ep_src] = torch.arange(total, dtype=torch.int64, device=ep_src.device)
    if bool((inv < 0).any()):
        raise RuntimeError(
            f"{name}: EP layout is not a byte permutation of the raw space")
    if int(tp_src.min()) < 0 or int(tp_src.max()) >= total:
        raise RuntimeError(
            f"{name}: TP byte map leaves the raw space [0, {total})")
    return inv[tp_src]


@dataclass(frozen=True)
class ByteWindow:
    """``rows`` runs of ``row_len`` bytes starting at ``base`` with stride
    ``stride`` in a flat byte space; ``rows == 1`` is the contiguous range
    [base, base + row_len)."""

    base: int
    rows: int
    stride: int
    row_len: int

    @property
    def nbytes(self):
        return self.rows * self.row_len


def covering_window(idx, name, limit=WINDOW_LOCALITY_LIMIT):
    """Smallest ``ByteWindow`` covering the needed indices ``idx`` (one run,
    or equal runs at a constant stride, else the bounding range) and the
    gather index of ``idx`` relative to the window's packed bytes. Raises by
    name when the window holds more than ``limit`` bytes per needed byte."""
    needed = int(idx.numel())
    if needed == 0:
        raise ValueError(f"{name}: empty gather")
    s = torch.sort(idx.reshape(-1)).values
    brk = torch.nonzero(s[1:] - s[:-1] != 1).flatten()
    starts = torch.cat((s[:1], s[brk + 1]))
    ends = torch.cat((s[brk], s[-1:])) + 1
    if starts.numel() == 1:
        length = int(ends[0] - starts[0])
        win = ByteWindow(int(starts[0]), 1, length, length)
    else:
        lens = ends - starts
        gaps = starts[1:] - starts[:-1]
        if bool((lens == lens[0]).all()) and bool((gaps == gaps[0]).all()):
            win = ByteWindow(int(starts[0]), int(starts.numel()),
                             int(gaps[0]), int(lens[0]))
        else:
            span = int(s[-1] - s[0]) + 1
            win = ByteWindow(int(s[0]), 1, span, span)
    if win.nbytes > int(limit) * needed:
        raise ValueError(
            f"{name}: TP slice is not local in the EP layout (covering "
            f"window {win} holds {win.nbytes} bytes for {needed} needed, "
            f"limit {limit}x); locality assumption broken")
    rel = idx - win.base
    local = (rel // win.stride) * win.row_len + rel % win.stride
    return win, local


def _window_views(parts, win, dst):
    """Partition a window into disjoint (pitched source, dense target) views."""
    if dst.dtype != torch.uint8 or not dst.is_contiguous() or dst.numel() != win.nbytes:
        raise ValueError(f"destination must be {win.nbytes} contiguous bytes")
    if win.rows == 1:
        a, b = win.base, win.base + win.row_len
        off = 0
        for part in parts:
            end = off + int(part.numel())
            lo, hi = max(a, off), min(b, end)
            if lo < hi:
                yield part[lo - off:hi - off].view(1, -1), dst[lo - a:hi - a].view(1, -1)
            off = end
        if b > off:
            raise ValueError(
                f"window {win} exceeds the {off}-byte EP operand space")
        return
    span_end = win.base + (win.rows - 1) * win.stride + win.row_len
    off = 0
    for part in parts:
        end = off + int(part.numel())
        if off <= win.base and span_end <= end:
            src = part.as_strided((win.rows, win.row_len), (win.stride, 1),
                                  part.storage_offset() + win.base - off)
            yield src, dst.view(win.rows, win.row_len)
            return
        off = end
    raise ValueError(
        f"strided window {win} spans more than one EP host container")


def copy_window(parts, win, dst):
    """Copy one window for the standalone TP staging/gather path."""
    for source, target in _window_views(parts, win, dst):
        if target.is_cuda and not source.is_cuda and not source.is_contiguous():
            _pitched_host_to_device(source, target)
        else:
            target.copy_(source, non_blocking=True)


class _LayerCopyPlan:
    """Shared target-address ownership check for resident layer copy plans."""

    def __init__(self, sources, blocks):
        self.sources = sources
        self.device = blocks[0].device
        self._bound_blocks = tuple(t.detach() for t in blocks)

    def _check_targets(self, blocks):
        bound = self._bound_blocks
        if len(blocks) != len(bound) or any(
            a.data_ptr() != b.data_ptr() for a, b in zip(blocks, bound)
        ):
            raise RuntimeError("resident refill destination address changed")


def _get_refill_batch_plan_cls():
    """Return the C++ ``core_engine.RefillBatchPlan`` class when built, else ``None``."""
    try:
        from batchgen import core_engine
    except Exception:
        return None
    return getattr(core_engine, "RefillBatchPlan", None)


def _op_spec(src, dst, *, patch_mode=0, dst_off=None, src_off=None):
    """Build the 8-tuple descriptor expected by C++ ``RefillBatchPlan``:
    ``(src_ptr_or_off, src_pitch, dst_ptr_or_off, dst_pitch, width_bytes,
    height_rows, patch_mode, src_is_device)``."""
    src_ptr_or_off = int(src_off) if patch_mode == 2 else int(src.data_ptr())
    dst_ptr_or_off = int(dst_off) if patch_mode == 1 else int(dst.data_ptr())
    dst_pitch = int(src.size(1)) if patch_mode == 1 else int(dst.stride(0))
    return (
        src_ptr_or_off,
        int(src.stride(0)),
        dst_ptr_or_off,
        dst_pitch,
        int(src.size(1)),
        int(src.size(0)),
        int(patch_mode),
        1 if src.is_cuda else 0,
    )


def _launch_cpp_refill_plan(cpp_plan, wire_base, device):
    """Launch a compiled C++ ``RefillBatchPlan`` on the current non-null stream."""
    current = torch.cuda.current_stream(device)
    stream = current if current.cuda_stream else _batch_stream(device)
    if stream is not current:
        stream.wait_stream(current)
    cpp_plan.launch(int(wire_base), int(stream.cuda_stream))
    if stream is not current:
        current.wait_stream(stream)


class ShuffledLayerCopy(_LayerCopyPlan):
    """One CUDA batch per layer. Both store and VMM addresses are stable.

    Retain aliases, never packed host slabs. Each expert contributes at most
    six descriptors (two split operands and two down operands). The disjoint
    destinations allow CUDA to reorder the copies within a batch.
    """

    def __init__(self, sources, windows, blocks):
        super().__init__(sources, blocks)
        self.ops = []
        self._cpp_plan = None
        cpp_cls = _get_refill_batch_plan_cls() if self.device.type == "cuda" else None
        specs = [] if cpp_cls is not None else None
        for i, expert in enumerate(sources):
            _check_host_expert(expert)
            parts = _ep_operand_parts(expert)
            for name, block in zip(OPERANDS, blocks, strict=True):
                for src, dst in _window_views(parts[name], windows[name], block[i].view(-1)):
                    if specs is not None:
                        specs.append(_op_spec(src, dst, patch_mode=0))
                    else:
                        self.ops.append(self._descriptor(src, dst) if dst.is_cuda else (src, dst))
        if specs:
            self._cpp_plan = cpp_cls(specs)

    @staticmethod
    def _descriptor(src, dst):
        from cuda.bindings import runtime as rt

        op = rt.cudaMemcpy3DBatchOp()
        for operand, tensor in ((op.src, src), (op.dst, dst)):
            ptr = tensor.data_ptr()
            operand.type = rt.cudaMemcpy3DOperandType.cudaMemcpyOperandTypePointer
            operand.op.ptr.ptr = ptr
            operand.op.ptr.rowLength = tensor.stride(0)
            operand.op.ptr.layerHeight = tensor.size(0)
        op.extent.width, op.extent.height, op.extent.depth = src.size(1), src.size(0), 1
        op.srcAccessOrder = rt.cudaMemcpySrcAccessOrder.cudaMemcpySrcAccessOrderStream
        return op

    def enqueue(self, blocks, scratch=None):
        """Queue the layer's copies; ``scratch`` is unused (no staging)."""
        self._check_targets(blocks)
        if self._cpp_plan is not None:
            _launch_cpp_refill_plan(self._cpp_plan, 0, self.device)
            return
        _enqueue_batch(self.ops, self.device)


def _check_host_expert(expert):
    # read_shuffled_views flattens these containers. A reshape that
    # allocated would leave a CUDA descriptor pointing at a temporary.
    for pair in expert.values():
        if any(t.device.type != "cpu" or t.dtype != torch.uint8
               or not t.is_contiguous() for t in pair):
            raise ValueError("resident refill needs contiguous uint8 host storage")


def _enqueue_batch(ops, device):
    """Run CPU (src, dst) pairs, or queue CUDA descriptors as one batch."""
    if device.type == "cpu":
        for src, dst in ops:
            dst.copy_(src, non_blocking=True)
        return
    if not ops:
        return

    from cuda.bindings import runtime as rt

    current = torch.cuda.current_stream(device)
    # CUDA batch copies cannot target the legacy NULL stream. Bridge it
    # with events only, preserving ordering for standalone shard builders.
    # The resident layer loop runs on a non-null copy stream: no bridge.
    stream = current if current.cuda_stream else _batch_stream(device)
    if stream is not current:
        stream.wait_stream(current)
    (err,) = rt.cudaMemcpy3DBatchAsync(len(ops), ops, 0, stream.cuda_stream)
    if err != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaMemcpy3DBatchAsync failed: {err}")
    if stream is not current:
        current.wait_stream(stream)


@lru_cache(maxsize=None)
def _batch_stream(device):
    return torch.cuda.Stream(device=device)


# ------------------------------- TP refill via whole-expert H2D + all-to-all --

def rank_interleaved_operands(rank_windows, part_bytes):
    """Operands whose TP rank windows tile one host part rank-interleaved.

    ``rank_windows[r]`` is rank r's ``{operand: ByteWindow}`` into the EP
    store and ``part_bytes[operand]`` the byte size of that operand's single
    host part. An operand qualifies when, for every rank r of
    ``len(rank_windows)``, its window is strided (``rows > 1``) with
    ``base == r * row_len`` and ``stride == tp_size * row_len``, all ranks
    share ``rows``/``row_len``, and ``rows * stride`` is the whole part. The
    part is then exactly ``[rows, tp_size, row_len]`` with rank r owning
    ``[:, r, :]``, so a whole expert can cross PCIe contiguously and be split
    on the device. Returns the qualifying names in the given order.
    """
    tp_size = len(rank_windows)
    names = []
    for name, part in part_bytes.items():
        first = rank_windows[0][name]
        if all(
            w.rows > 1 and w.rows == first.rows and w.row_len == first.row_len
            and w.base == r * w.row_len and w.stride == tp_size * w.row_len
            and w.rows * w.stride == int(part)
            for r, w in enumerate(win[name] for win in rank_windows)
        ):
            names.append(name)
    return tuple(names)


# Bytes of all-gather output per collective in the expert-split refill. Bounds
# the receive buffer to one chunk instead of every rank's whole layer slab,
# while staying large enough (1 GiB) to cut collective launch count ~9x without
# triggering NCCL P2P send/recv buffer leaks from all_to_all_single.
SPLIT_GATHER_CHUNK_BYTES = 1024 * 1024**2


class ExpertSplitScratch:
    """Device staging, receive buffers and the redistribution pipeline that
    one layer loop reuses.

    The resident build/refill loop creates one, passes it to every layer and
    releases it after the final stream sync, so the transient bytes never
    outlive the refill. Buffers grow to the largest request and never move
    otherwise, so consecutive layers reuse the same addresses.

    ``slots`` wire slabs rotate over consecutive layers (``next_slot``). With
    two, layer L's PCIe H2D (caller's copy stream) fills one slab while layer
    L-1's NVLink redistribution (``comm_stream``) still reads the other; the
    per-slot ``h2d_done``/``comm_done`` events order the hand-offs, so the
    only waits are GPU-GPU. The owner calls ``join`` on its copy stream
    before its single sync, so that sync also covers the redistribution.
    """

    def __init__(self, slots=2):
        if int(slots) < 1:
            raise ValueError(f"expert-split scratch needs >= 1 slot, got {slots}")
        self.slots = int(slots)
        self._buffers = {}
        self._next = 0
        self._slot_used = [False] * self.slots
        self._comm_stream = None
        self._h2d_done = None
        self._comm_done = None

    def get(self, key, nbytes, device):
        buf = self._buffers.get(key)
        if buf is None or buf.numel() < nbytes or buf.device != device:
            if buf is not None and self._comm_stream is not None:
                # Queued redistribution may still read the old buffer.
                buf.record_stream(self._comm_stream)
            buf = torch.empty(int(nbytes), dtype=torch.uint8, device=device)
            self._buffers[key] = buf
        return buf[:nbytes]

    def next_slot(self):
        """The wire slot of the next layer, round robin."""
        slot = self._next
        self._next = (slot + 1) % self.slots
        return slot

    def comm_pipeline(self, device):
        """``(comm_stream, h2d_done, comm_done)``, created on first use."""
        if self._comm_stream is None:
            self._comm_stream = torch.cuda.Stream(device=device)
            self._h2d_done = tuple(torch.cuda.Event() for _ in range(self.slots))
            self._comm_done = tuple(torch.cuda.Event() for _ in range(self.slots))
        return self._comm_stream, self._h2d_done, self._comm_done

    def wait_slot_free(self, slot, stream):
        """Order ``stream``'s next writes to ``slot`` after its last reader."""
        if self._slot_used[slot]:
            stream.wait_event(self._comm_done[slot])

    def mark_slot_used(self, slot):
        self._slot_used[slot] = True

    def join(self, stream):
        """Make ``stream`` wait for every queued redistribution."""
        if self._comm_stream is not None:
            stream.wait_stream(self._comm_stream)

    @property
    def nbytes(self):
        return sum(int(b.numel()) for b in self._buffers.values())

    def release(self):
        if self._comm_stream is not None:
            # Stream-ordered frees: an error path may release with
            # redistribution still queued behind the buffers.
            for buf in self._buffers.values():
                buf.record_stream(self._comm_stream)
        self._buffers.clear()
        self._next = 0
        self._slot_used = [False] * self.slots
        self._comm_stream = self._h2d_done = self._comm_done = None


class ExpertSplitA2ACopy(_LayerCopyPlan):
    """TP refill that never reads rank-interleaved runs over PCIe.

    Operands in ``split`` are rank-interleaved in every host part (see
    ``rank_interleaved_operands``): a direct copy would read ``rows`` short
    runs per expert at the TP pitch. Instead rank r copies the WHOLE parts of
    its own expert block ``[r * E/tp, (r + 1) * E/tp)`` contiguously into one
    fused per-layer wire slab, expert-major (each local expert's split parts,
    e.g. g2 packed then g2 scale, back to back), then redistributes it with
    chunked ``dist.all_gather_into_tensor`` over ``tp_group`` (avoiding
    ``dist.all_to_all_single`` P2P channel leaks) and slices
    ``[:, :, :, tp_rank, :]`` of every gathered chunk directly into experts
    ``[s * E/tp + c0, s * E/tp + c1)`` of each destination block, one copy
    per operand per chunk. Every other operand keeps its direct window copy
    into the destination block. All host reads of one layer go in one CUDA
    batch on the caller's (copy) stream (via C++ ``RefillBatchPlan`` when
    available).

    On CUDA the redistribution runs on the scratch's ``comm_stream`` behind a
    per-slot ``h2d_done`` event, and the slot's next H2D waits that slot's
    ``comm_done``: with a two-slot scratch, layer L's PCIe H2D overlaps layer
    L-1's NVLink gather. A caller without a scratch gets a one-slot scratch
    whose redistribution its current stream joins before return.

    Collective: every rank of ``tp_group`` must enqueue the same layers in
    the same order (the resident layer loop does).
    """

    def __init__(self, sources, windows, blocks, *, tp_rank, tp_size, tp_group, split,
                 gather_chunk_bytes=None):
        E = len(sources)
        tp_rank, tp_size = int(tp_rank), int(tp_size)
        if tp_size < 2 or not 0 <= tp_rank < tp_size or E % tp_size:
            raise ValueError(
                f"expert-split refill needs E={E} divisible by tp_size={tp_size} > 1 "
                f"and a valid rank, got rank {tp_rank}")
        if not split or any(name not in OPERANDS for name in split):
            raise ValueError(f"expert-split refill got operands {split}")
        super().__init__(sources, blocks)
        self.tp_group = tp_group
        self.tp_rank, self.tp_size = tp_rank, tp_size
        self.local = E // tp_size
        self._cpp_plan = None
        cpp_cls = _get_refill_batch_plan_cls() if self.device.type == "cuda" else None
        specs = [] if cpp_cls is not None else None
        self.direct = []
        for i, expert in enumerate(sources):
            _check_host_expert(expert)
            parts = _ep_operand_parts(expert)
            for name, block in zip(OPERANDS, blocks, strict=True):
                if name in split:
                    continue
                for src, dst in _window_views(parts[name], windows[name], block[i].view(-1)):
                    if specs is not None:
                        specs.append(_op_spec(src, dst, patch_mode=0))
                    else:
                        self.direct.append(
                            ShuffledLayerCopy._descriptor(src, dst) if dst.is_cuda else (src, dst))
        # name -> (block index, rows, row_len, part bytes)
        self.split = {}
        # name -> byte offset of the part inside one expert's wire record
        self.wire_offsets = {}
        self.wire_bytes = 0
        for name in split:
            win = windows[name]
            part = win.rows * win.stride
            k = OPERANDS.index(name)
            if int(blocks[k][0].numel()) != win.nbytes:
                raise ValueError(
                    f"{name}: destination expert holds {blocks[k][0].numel()} bytes, "
                    f"window {win} holds {win.nbytes}")
            self.split[name] = (k, win.rows, win.row_len, part)
            self.wire_offsets[name] = self.wire_bytes
            self.wire_bytes += part
        self.total_wire_bytes = self.local * self.wire_bytes
        chunk_bytes = SPLIT_GATHER_CHUNK_BYTES if gather_chunk_bytes is None else gather_chunk_bytes
        # Local experts per all-gather: at least one, else the chunk bound.
        self.chunk_experts = max(1, min(
            self.local, int(chunk_bytes) // (self.tp_size * self.wire_bytes)))
        # (name, local expert, CUDA descriptor or CPU host part)
        self.staged = []
        first = self.tp_rank * self.local
        for j in range(self.local):
            for name in split:
                part = self.split[name][3]
                host = _ep_operand_parts(sources[first + j])[name]
                if len(host) != 1 or int(host[0].numel()) != part:
                    raise ValueError(
                        f"{name}: expert {first + j} is not one {part}-byte host part")
                src = host[0].view(1, -1)
                if specs is not None:
                    specs.append(_op_spec(
                        src, src, patch_mode=1, dst_off=self._wire_offset(name, j)))
                else:
                    # The wire address is patched per enqueue (the slab belongs
                    # to the caller's layer loop, not to this plan).
                    self.staged.append(
                        (name, j, ShuffledLayerCopy._descriptor(src, src)
                         if self.device.type == "cuda" else src))
        if specs:
            self._cpp_plan = cpp_cls(specs)

    def _wire_offset(self, name, j):
        return j * self.wire_bytes + self.wire_offsets[name]

    def enqueue(self, blocks, scratch=None):
        self._check_targets(blocks)
        owned = scratch is None
        scratch = ExpertSplitScratch(slots=1) if owned else scratch
        slot = scratch.next_slot()
        wire = scratch.get(("wire", slot), self.total_wire_bytes, self.device)
        if self.device.type != "cuda":
            ops = list(self.direct)
            for name, j, src in self.staged:
                off = self._wire_offset(name, j)
                ops.append((src, wire[off:off + src.numel()].view(1, -1)))
            _enqueue_batch(ops, self.device)
            self._redistribute(wire, blocks, scratch)
            if owned:
                scratch.release()
            return
        comm, h2d_done, comm_done = scratch.comm_pipeline(self.device)
        copy = torch.cuda.current_stream(self.device)
        # The slab's previous layer may still be gathering from it.
        scratch.wait_slot_free(slot, copy)
        base = wire.data_ptr()
        if self._cpp_plan is not None:
            _launch_cpp_refill_plan(self._cpp_plan, base, self.device)
        else:
            for name, j, op in self.staged:
                op.dst.op.ptr.ptr = base + self._wire_offset(name, j)
            _enqueue_batch(self.direct + [op for _, _, op in self.staged], self.device)
        h2d_done[slot].record(copy)
        comm.wait_event(h2d_done[slot])
        with torch.cuda.stream(comm):
            self._redistribute(wire, blocks, scratch)
            comm_done[slot].record(comm)
        scratch.mark_slot_used(slot)
        if owned:
            scratch.join(copy)
            scratch.release()

    def _redistribute(self, wire, blocks, scratch):
        """Chunked all-gather of the wire slab, sliced into the blocks on the
        current stream. One receive buffer serves every chunk: the gathers
        and slice copies of every layer are ordered on that one stream."""
        import torch.distributed as dist

        tp, local, rec = self.tp_size, self.local, self.wire_bytes
        step = self.chunk_experts
        recv = scratch.get(("gather",), tp * step * rec, self.device)
        dst_chunks = {
            name: blocks[k].view(tp, local, rows, row_len)
            for name, (k, rows, row_len, _) in self.split.items()
        }
        for c0 in range(0, local, step):
            c1 = min(c0 + step, local)
            count = c1 - c0
            out = recv[:tp * count * rec]
            dist.all_gather_into_tensor(
                out, wire[c0 * rec:c1 * rec], group=self.tp_group)
            gathered = out.view(tp, count, rec)
            for name, (_, rows, row_len, part) in self.split.items():
                off = self.wire_offsets[name]
                src = gathered[:, :, off:off + part].unflatten(2, (rows, tp, row_len))
                dst_chunks[name][:, c0:c1].copy_(src[:, :, :, self.tp_rank, :])


def _pitched_host_to_device(src, dst):
    """Avoid PyTorch's CPU packing of narrow strided down-weight rows."""
    from cuda.bindings import runtime as cudart

    stream = torch.cuda.current_stream(dst.device).cuda_stream
    (err,) = cudart.cudaMemcpy2DAsync(
        dst.data_ptr(), dst.stride(0),
        src.data_ptr(), src.stride(0),
        src.size(1), src.size(0),
        cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, stream,
    )
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaMemcpy2DAsync failed for {src.shape}: {err}")


# ------------------------------------------- TP slices from the EP store --

@dataclass(eq=False)
class TpFromEpMaps:
    """Per-operand EP byte windows and gather indices of one TP rank."""

    N: int
    K: int
    tp_rank: int
    tp_size: int
    windows: dict
    index: dict

    @property
    def n(self):
        return self.N // self.tp_size


def _raw_positions(N, K, tp_rank, tp_size, device):
    """Full-raw-space positions of one rank's materialize inputs, in the
    input shapes. Raw spaces per operand: g1 = cat(w3, w1) rows [2N, K/2]
    (scales [2N, K/32]); w2 = stored [N/2, K] (scales [N/32, K])."""
    ranges = raw_rank_row_ranges(N, tp_rank, tp_size)
    lo, hi = ranges["g1"]
    p_lo, p_hi = ranges["w2_packed"]
    s_lo, s_hi = ranges["w2_scale"]

    def ar(a, b):
        return torch.arange(a, b, dtype=torch.int64, device=device)

    g1_rows = torch.cat((ar(lo, hi), ar(N + lo, N + hi)))
    return (
        g1_rows[:, None] * (K // 2) + ar(0, K // 2)[None, :],
        g1_rows[:, None] * (K // 32) + ar(0, K // 32)[None, :],
        ar(p_lo, p_hi)[:, None] * K + ar(0, K)[None, :],
        ar(s_lo, s_hi)[:, None] * K + ar(0, K)[None, :],
    )


def tp_from_ep_gather_maps(N, K, tp_rank, tp_size, device, permute_cache, *,
                           cache_index=True):
    """Cached per (device, N, K, tp_rank, tp_size): for each operand the EP
    byte window covering this rank's bytes and the int64 device index into
    that window's packed bytes. Derived by tracing
    ``materialize_trtllm_shuffled`` on position-encoded inputs; needs no
    weights.

    Pass ``cache_index=False`` when the caller only validates ``index`` once
    and keeps ``windows`` (avoiding retaining GPU int64 gather tensors in
    ``_TP_FROM_EP_MAPS``).
    """
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    key = (str(device), int(N), int(K), int(tp_rank), int(tp_size))
    hit = _TP_FROM_EP_MAPS.get(key)
    if hit is not None:
        return hit
    N, K, tp_rank, tp_size = key[1:]

    def transform(*planes):
        return materialize_trtllm_shuffled(*planes, permute_cache)

    ep_src = trace_byte_sources(transform, _raw_positions(N, K, 0, 1, device))
    tp_pos = _raw_positions(N, K, tp_rank, tp_size, device)
    tp_src = trace_byte_sources(transform, tp_pos)
    windows, index = {}, {}
    for name, ep, tp, pos in zip(OPERANDS, ep_src, tp_src, tp_pos):
        if not torch.equal(torch.sort(tp).values,
                           torch.sort(pos.reshape(-1)).values):
            raise RuntimeError(
                f"{name}: TP materialize does not move each raw slice byte "
                "exactly once")
        idx = compose_into_ep(ep, tp, name)
        windows[name], index[name] = covering_window(idx, name)
    maps = TpFromEpMaps(N, K, tp_rank, tp_size, windows, index)
    if cache_index:
        _TP_FROM_EP_MAPS[key] = maps
    return maps


def _ep_operand_parts(src):
    """Flat host byte spaces of one expert's EP-shuffled operands, in the
    order the EP layout lays them out (``read_shuffled_views(src, 0, 1)``):
    g1 packed = w3 then w1 rows, g1 scale = w3 then w1 scale bytes,
    g2 packed = w2 packed bytes, g2 scale = w2 scale bytes."""
    from batchgen.ops.moe.expert_store_shuffle import read_shuffled_views

    top, bot, s_a, s_b, g2p, g2s = read_shuffled_views(src, 0, 1)
    return {
        "g1_packed": (top.reshape(-1), bot.reshape(-1)),
        "g1_scale": (s_a, s_b),
        "g2_packed": (g2p.reshape(-1),),
        "g2_scale": (g2s,),
    }


def stage_ep_windows(expert_sources, device, maps):
    """H2D every expert's covering EP window per operand into batched
    [E, window bytes] uint8 device staging tensors (per-call allocations)."""
    E, N, K = _store_geometry(expert_sources, "stage_ep_windows")
    if (N, K) != (maps.N, maps.K):
        raise ValueError(
            f"store geometry N={N}, K={K} does not match the gather maps "
            f"N={maps.N}, K={maps.K}")
    staging = {
        name: torch.empty(E, maps.windows[name].nbytes, dtype=torch.uint8,
                          device=device)
        for name in OPERANDS
    }
    for i, src in enumerate(expert_sources):
        parts = _ep_operand_parts(src)
        for name in OPERANDS:
            copy_window(parts[name], maps.windows[name], staging[name][i])
    return staging


def select_tp_from_ep(staging, maps):
    """Staged EP windows -> this rank's shuffled operands, shaped like
    ``materialize_trtllm_shuffled``: (g1_w [E, 2n, K/2], g1_s [E, 2n*K/32],
    g2_w [E, K, n/2], g2_s [E, K*n/32])."""
    n, K = maps.n, maps.K
    shapes = {
        "g1_packed": (2 * n, K // 2),
        "g1_scale": (2 * n * (K // 32),),
        "g2_packed": (K, n // 2),
        "g2_scale": (K * (n // 32),),
    }
    out = []
    for name in OPERANDS:
        st = staging[name]
        out.append(st.index_select(1, maps.index[name]).reshape(
            (int(st.shape[0]),) + shapes[name]))
    return tuple(out)
