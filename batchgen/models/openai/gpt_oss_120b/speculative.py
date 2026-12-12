"""Model-local contracts for GPT-OSS speculative target outputs.

Depends only on PyTorch and the existing Transformers output container.
Scheduling, acceptance, and KV allocation remain caller responsibilities.
"""

from dataclasses import dataclass

import torch
from transformers.modeling_outputs import CausalLMOutputWithPast


def validate_capture_layer_indices(
    capture_layer_indices: tuple[int, ...], num_layers: int
) -> tuple[int, ...]:
    """Validate zero-based decoder output taps before running any layers."""
    if not isinstance(capture_layer_indices, tuple):
        raise ValueError(
            "capture_layer_indices must be a tuple of layer indices"
        )
    if any(
        type(idx) is not int or not 0 <= idx < num_layers
        for idx in capture_layer_indices
    ):
        raise ValueError(
            f"capture_layer_indices must be integers in [0, {num_layers})"
        )
    if len(set(capture_layer_indices)) != len(capture_layer_indices):
        raise ValueError("capture_layer_indices must not contain duplicates")
    return capture_layer_indices


@dataclass
class GptOssCapturedOutput(CausalLMOutputWithPast):
    """Language-model output with selected, pre-final-norm layer residuals."""

    captured_hidden_states: dict[int, torch.Tensor] | None = None
