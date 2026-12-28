"""One-time post-load shuffle of the MXFP4 expert weight_storage.

The on-disk converted checkpoint stays RAW (checkpoint-native packing, w2
transposed — the universal format); at SERVER STARTUP the workers rewrite the
SHM expert slots IN PLACE to the trtllm-gen shuffled layout. The store ALWAYS
holds the EP prefill layout (tp_size 1, full n = N) regardless of the decode
layout: the streamed prefill ring and EP decode read it with
zero transformation; TP decode gathers its rank slice from it at configure
(``expert_layout_device.tp_from_ep_gather_maps``). The forward contains no
dequant.

Container byte mapping (names and byte counts unchanged — the reconciliation,
name map, slot ABI and C++ copies are untouched; offline-marlin precedent):

With N = intermediate size, K = latent size, R = tp_size (1 for the store;
the helpers keep R for the device-materialize reference), n = N // R, per
expert and per rank r (rows ``lo = r*n``):

- g1 = [up(w3) slice; gate(w1) slice] packed [2n, K/2], row-permuted by the
  kernel's cached w3_w1 permute ->
  ``w3.weight_packed[lo:lo+n]`` := shuffled rows [0:n),
  ``w1.weight_packed[lo:lo+n]`` := shuffled rows [n:2n).
- g1 scales [2n, K/32] permuted + ``block_scale_interleave`` -> one flat blob
  of 2n*K/32 bytes; its first/second halves land in
  ``w3.weight_scale[lo:lo+n]`` / ``w1.weight_scale[lo:lo+n]`` (pure byte
  containers: the interleaved blob has no per-row meaning).
- g2 = w2 slice in kernel orientation [K, n/2] (transpose of the stored
  [n/2, K] rows), row-permuted by the kernel's w2 permute; its row-major
  bytes land in the stored ``w2.weight_packed`` rows [lo/2:(lo+n)/2).
  Scales analogously into ``w2.weight_scale`` rows [lo/32:(lo+n)/32).

The consumer (decode build / prefill shard wrap) re-reads exactly these
slices and views, so writer and reader share the two helpers below.

Idempotence: the pass runs once per weights SHM generation. A marker file
keyed by the PS shm_name (a fresh uuid per server start) is written by rank 0
after the cross-rank barrier; a worker-pool restart (#490) sees the marker
for the SAME shm and skips. Ranks split the MoE layers round-robin.
"""

import json
import logging
import os
import time

import torch

_MARKER_DIR = "/dev/shm"


def _marker_path(shm_name):
    safe = str(shm_name).strip("/").replace("/", "_")
    return os.path.join(_MARKER_DIR, f"batchgen_expert_shuffle_{safe}.json")


def expert_store_shuffle_state(shm_name):
    """None (raw) or the marker payload dict of an already-shuffled store."""
    path = _marker_path(shm_name)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _expert_sources(get_tensor, layer_idx, expert):
    t = get_tensor(f"routed_expert_{layer_idx}_{expert}")
    return {
        "w1": (t["w1.weight_packed"], t["w1.weight_scale"]),
        "w3": (t["w3.weight_packed"], t["w3.weight_scale"]),
        "w2": (t["w2.weight_packed"], t["w2.weight_scale"]),
    }


def _shuffle_one_expert(src, device, tp_size, permute_cache):
    """Rewrite one expert's host containers in place (all tp_size rank
    slices). Returns the device tensors of the LAST rank processed for the
    caller's readback check."""
    from flashinfer.fused_moe.core import (
        _maybe_get_cached_w3_w1_permute_indices,
        get_w2_permute_indices_with_cache,
    )
    from flashinfer.quantization.fp4_quantization import block_scale_interleave

    w1p, w1s = src["w1"]
    w3p, w3s = src["w3"]
    w2p, w2s = src["w2"]
    N = int(w1p.shape[0])
    K = int(w1p.shape[1]) * 2
    if tuple(w2p.shape) != (N // 2, K):
        raise ValueError(
            f"expert store shuffle expects the native transposed w2 "
            f"[{N // 2}, {K}], got {tuple(w2p.shape)}")
    if N % tp_size != 0 or (N // tp_size) % 64 != 0:
        raise ValueError(
            f"N={N} not divisible into 64-aligned slices by tp_size={tp_size}")
    n = N // tp_size
    last = None
    for r in range(tp_size):
        lo = r * n
        g1p = torch.empty(2 * n, K // 2, dtype=torch.uint8, device=device)
        g1p[:n].copy_(w3p[lo:lo + n], non_blocking=True)
        g1p[n:].copy_(w1p[lo:lo + n], non_blocking=True)
        g1s = torch.empty(2 * n, K // 32, dtype=torch.uint8, device=device)
        g1s[:n].copy_(w3s[lo:lo + n], non_blocking=True)
        g1s[n:].copy_(w1s[lo:lo + n], non_blocking=True)
        g2p = torch.empty(n // 2, K, dtype=torch.uint8, device=device)
        g2p.copy_(w2p[lo // 2:(lo + n) // 2], non_blocking=True)
        g2p = g2p.t().contiguous()                     # [K, n/2]
        g2s = torch.empty(n // 32, K, dtype=torch.uint8, device=device)
        g2s.copy_(w2s[lo // 32:(lo + n) // 32], non_blocking=True)
        g2s = g2s.t().contiguous()                     # [K, n/32]

        p = _maybe_get_cached_w3_w1_permute_indices(
            permute_cache, g1p, 128, is_gated_act_gemm=True)
        g1p_sh = g1p[p.to(device)].contiguous()
        p_sf = _maybe_get_cached_w3_w1_permute_indices(
            permute_cache, g1s, 128, num_elts_per_sf=16,
            is_gated_act_gemm=True)
        g1s_sh = block_scale_interleave(
            g1s[p_sf.to(device)].contiguous()).reshape(-1)
        p2 = get_w2_permute_indices_with_cache(
            permute_cache, g2p, 128, is_gated_act_gemm=True)
        g2p_sh = g2p[p2.to(device)].contiguous()
        p2_sf = get_w2_permute_indices_with_cache(
            permute_cache, g2s, 128, num_elts_per_sf=16,
            is_gated_act_gemm=True)
        g2s_sh = block_scale_interleave(
            g2s[p2_sf.to(device)].contiguous()).reshape(-1)

        # D2H write-back into the SHM container views.
        w3p[lo:lo + n].copy_(g1p_sh[:n])
        w1p[lo:lo + n].copy_(g1p_sh[n:])
        half = n * (K // 32)
        w3s[lo:lo + n].copy_(g1s_sh[:half].view(n, K // 32))
        w1s[lo:lo + n].copy_(g1s_sh[half:].view(n, K // 32))
        w2p[lo // 2:(lo + n) // 2].copy_(g2p_sh.reshape(n // 2, K))
        w2s[lo // 32:(lo + n) // 32].copy_(g2s_sh.view(n // 32, K))
        last = (g1p_sh, g1s_sh, g2p_sh, g2s_sh, r)
    return last


def read_shuffled_views(src, rank, tp_size):
    """The consumer's view of one expert's shuffled host containers for
    ``rank``: (g1_packed [2n, K/2], g1_scale_flat [2n*K/32] u8,
    g2_packed [K, n/2], g2_scale_flat [K*n/32] u8), all HOST slices/views
    sharing the writer's byte mapping."""
    w1p, w1s = src["w1"]
    w3p, w3s = src["w3"]
    w2p, w2s = src["w2"]
    N = int(w1p.shape[0])
    K = int(w1p.shape[1]) * 2
    n = N // tp_size
    lo = rank * n
    g1p_top = w3p[lo:lo + n]
    g1p_bot = w1p[lo:lo + n]
    g1s_a = w3s[lo:lo + n].reshape(-1)
    g1s_b = w1s[lo:lo + n].reshape(-1)
    g2p = w2p[lo // 2:(lo + n) // 2].reshape(-1).view(K, n // 2)
    g2s = w2s[lo // 32:(lo + n) // 32].reshape(-1)
    return g1p_top, g1p_bot, g1s_a, g1s_b, g2p, g2s


def shuffle_expert_store_inplace(get_tensor, moe_layer_indices, num_experts,
                                 device, comm, world_size, rank, *,
                                 moe_layout, shm_name):
    """Run the one-time pass: ranks split layers round-robin, barrier, rank 0
    writes the marker. Returns the marker payload.

    The store is always shuffled to the EP layout (tp_size 1);
    ``moe_layout`` (the decode layout) is only recorded in the marker."""
    state = expert_store_shuffle_state(shm_name)
    if state is not None:
        logging.info(
            "[EXPERT_STORE_SHUFFLE] store %s already shuffled (%s); skip",
            shm_name, state)
        return state
    if moe_layout not in ("ep", "tp"):
        raise ValueError(f"moe_layout must be 'ep' or 'tp', got {moe_layout!r}")
    tp_size = 1
    t0 = time.perf_counter()
    permute_cache = {}
    owned = [l for i, l in enumerate(sorted(moe_layer_indices))
             if i % max(int(world_size), 1) == int(rank)]
    checked = False
    for layer_idx in owned:
        for e in range(int(num_experts)):
            src = _expert_sources(get_tensor, layer_idx, e)
            last = _shuffle_one_expert(src, device, tp_size, permute_cache)
            if not checked:
                _readback_check(src, last, tp_size, device)
                checked = True
        torch.cuda.synchronize(device)
    if comm is not None and world_size > 1:
        flag = torch.ones(1, device=device)
        with comm.change_state(enable=True):
            comm.all_reduce(flag)
        torch.cuda.synchronize(device)
    payload = {
        "layout": "trtllm_shuffled",
        "sharding": "ep",
        "moe_decode_layout": moe_layout,
        "tp_size": tp_size,
        "epilogue_tile_m": 128,
        "shm_name": str(shm_name),
    }
    if int(rank) == 0:
        tmp = _marker_path(shm_name) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, _marker_path(shm_name))
    logging.info(
        "[EXPERT_STORE_SHUFFLE] rank %d shuffled %d layers x %d experts "
        "(store=ep decode_layout=%s) in %.1fs",
        rank, len(owned), num_experts, moe_layout,
        time.perf_counter() - t0)
    return payload


def _readback_check(src, last, tp_size, device):
    """Writer/reader bookkeeping gate: re-read the LAST written rank slice
    through the consumer mapping and require byte identity with the device
    tensors just computed. Catches slice offsets and container splits, by
    name."""
    g1p_sh, g1s_sh, g2p_sh, g2s_sh, r = last
    g1p_top, g1p_bot, g1s_a, g1s_b, g2p, g2s = read_shuffled_views(
        src, r, tp_size)
    n = g1p_top.shape[0]
    if not torch.equal(g1p_top.to(device), g1p_sh[:n]):
        raise RuntimeError("expert store shuffle readback FAILED: g1 top rows")
    if not torch.equal(g1p_bot.to(device), g1p_sh[n:]):
        raise RuntimeError("expert store shuffle readback FAILED: g1 bottom rows")
    host_scale = torch.cat((g1s_a, g1s_b)).to(device)
    if not torch.equal(host_scale, g1s_sh):
        raise RuntimeError("expert store shuffle readback FAILED: g1 scales")
    if not torch.equal(g2p.to(device).reshape(-1), g2p_sh.reshape(-1)):
        raise RuntimeError("expert store shuffle readback FAILED: g2 rows")
    if not torch.equal(g2s.to(device), g2s_sh):
        raise RuntimeError("expert store shuffle readback FAILED: g2 scales")
