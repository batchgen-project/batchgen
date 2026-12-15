"""Packed DP and EP8 execution for backbone and DSpark feed-forward layers."""

import torch
from torch import nn
from torch.nn import functional as F

from .serving_fp4_moe import DeepSeekV41FP4MoEBackend
from .serving_mxfp8 import mxfp8_linear

MODULE_CONTRACT = {
    "purpose": "Route tokens, exchange EP8 rows and reduce experts in checkpoint order.",
    "state_lifetime": "phase",
    "owned_mutable_state": ("ServingMoE.backend",),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.serving_fp4_moe",
        "batchgen.models.deepseek.deepseekv41_flash.serving_mxfp8",
    ),
}


def route(x, weights, top_k, route_scale, image_mask):
    scores = F.softplus(F.linear(x.float(), weights["gate.weight"].float())).sqrt()
    bias = weights["gate.bias"]
    if image_mask is not None:
        bias = torch.where(image_mask[:, None], weights["gate.bias_vl"], bias)
    ids = (scores + bias).topk(top_k, -1).indices
    # Keep the normalisation in topk order. The final sum, by contrast,
    # accumulates in global expert order, including across EP ranks.
    scales = scores.gather(1, ids)
    if top_k > 1:
        scales = scales / (scales.sum(-1, keepdim=True) + 1e-20)
    ids, order = ids.sort(dim=-1)
    return ids, (scales * route_scale).gather(1, order)


def _all_to_all(comm, send):
    """Equal-split AllToAll on the worker communicator and current stream."""
    if not comm.available or comm.world_size != 8 or send.size(0) != 8:
        raise RuntimeError("V4.1 EP8 requires the worker's eight-rank NCCL group")
    send = send.contiguous()
    receive = torch.empty_like(send)
    with comm.change_state(enable=True):
        comm.group_start()
        try:
            for peer in range(8):
                comm.send(send[peer], peer)
                comm.recv(receive[peer], peer)
        finally:
            comm.group_end()
    return receive


def dispatch(x, ids, scales, local_experts):
    """One fixed-size packet per peer and token, independent of routing skew.

    The activation is sent once even if several routes hit the same peer.
    Carry local IDs and FP32 routing weights in the tail of a byte packet.
    The zero-weight lanes have no contribution. No GPU counts reach the CPU.
    """
    peers = torch.arange(8, device=x.device)[:, None, None]
    live = ids[None] // local_experts == peers
    local = torch.where(live, ids[None] % local_experts, 0)
    metadata = torch.cat((local.float(), torch.where(live, scales[None], 0)), -1)
    activations = torch.where(live.any(-1, keepdim=True), x[None], 0)
    return torch.cat(
        (activations.view(torch.uint8), metadata.view(torch.uint8)), -1
    )


def unpack(packet, hidden):
    x = packet[..., : 2 * hidden].contiguous().view(torch.bfloat16)
    metadata = packet[..., 2 * hidden :].contiguous().view(torch.float32)
    ids, scales = metadata.flatten(0, 1).chunk(2, -1)
    return x.flatten(0, 1), ids.long(), scales.contiguous()


def combine(returned, ids, local_experts):
    """Gather only the owning rank for each of the original top-k lanes."""
    row = torch.arange(len(ids), device=ids.device)[:, None]
    lane = torch.arange(ids.size(1), device=ids.device)
    return returned[ids // local_experts, row, lane]


def routed_rows(x, ids, scales, backend, comm):
    """Accumulate in FP32 until the shared expert is added."""
    total = torch.zeros_like(x, dtype=torch.float32)
    if backend.experts in (384, 128):
        lanes = backend(x, ids, scales, return_lanes=True)
        for contribution in lanes.unbind(1):
            total.add_(contribution)
        return total
    inbound = _all_to_all(comm, dispatch(x, ids, scales, backend.experts))
    activations, local, weights = unpack(inbound, x.size(-1))
    # Each peer owns a contiguous expert range and rounds its subtotal to BF16.
    peer_sums = backend(activations, local, weights, return_lanes=False)
    returned = _all_to_all(comm, peer_sums.unflatten(0, (8, len(x))))
    for peer_out in returned.unbind(0):
        total.add_(peer_out)
    return total


def shared_expert(x, weights, limit):
    def linear(x, name):
        prefix = "shared_experts." + name
        return mxfp8_linear(
            x, weights[prefix + ".weight"], weights[prefix + ".scale"]
        )

    gate = linear(x, "w1").float().clamp_max(limit)
    up = linear(x, "w3").float().clamp(-limit, limit)
    return linear((F.silu(gate) * up).bfloat16(), "w2")


class ServingMoE(nn.Module):
    def __init__(self, config, comm, *, draft=False):
        super().__init__()
        self.comm = comm
        self.top_k = (
            config.dspark_num_experts_per_tok if draft else config.num_experts_per_tok
        )
        self.route_scale = config.routed_scaling_factor
        self.limit = config.swiglu_limit
        self.backend = None

    def bind_resident(self, packed):
        self.backend = DeepSeekV41FP4MoEBackend.from_packed(*packed)

    def forward(self, x, image_mask=None, *, weights):
        original = x.shape
        x = x.reshape(-1, original[-1]).contiguous()
        ids, scales = route(x, weights, self.top_k, self.route_scale, image_mask)
        backend = self.backend
        if backend is None:
            # A streamed slot is refilled for every use, including the scales.
            backend = DeepSeekV41FP4MoEBackend.from_packed(*weights["packed"])
        if weights["gate.weight"].size(0) != backend.experts * (
            8 if backend.experts in (48, 16) else 1
        ):
            raise ValueError("router and expert layout disagree")
        total = routed_rows(x, ids, scales, backend, self.comm)
        total.add_(shared_expert(x, weights, self.limit))
        return total.bfloat16().view(original)
