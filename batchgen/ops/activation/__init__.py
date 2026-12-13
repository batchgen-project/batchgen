"""Pointwise activations shared by operator pipelines."""

from torch.nn.functional import silu


def silu_mul(gate, up):
    """Apply SiLU to the gate before combining it with the up projection."""
    return silu(gate) * up
