"""Resident FP8 experts with the HY4 EP collective schedule."""
import torch
from torch.distributed import ReduceOp

from batchgen.ops.moe.fused_moe_bf16_resident import ResidentEPMoELayer

from .fp8_moe import grouped_moe


class ResidentFP8MoE(ResidentEPMoELayer):
    def __init__(self, stack, **kwargs):
        super().__init__(w13=stack.w13_fp8, w2=stack.w2_fp8, **kwargs)
        self.stack = stack

    def _forward_chunk(self, padded, gate):
        rows, hidden = padded.shape
        tokens = padded
        if self.world_size > 1:
            tokens = padded.new_empty((self.world_size * rows, hidden))
            with self.comm.change_state(enable=True):
                self.comm.all_gather(tokens, padded)
        weights, ids = gate.route_local_ep(tokens, expert_start=self.expert_start,
                                           num_local_experts=self.num_local_experts)
        partial = grouped_moe(
            self.stack, tokens, weights, ids,
            swiglu_limit=self.swiglu_limit,
            total_experts=self.num_local_experts * self.world_size,
        )
        if self.world_size == 1:
            return partial
        result = torch.empty_like(padded)
        with self.comm.change_state(enable=True):
            self.comm.reduce_scatter(result, partial, op=ReduceOp.SUM)
        return result
