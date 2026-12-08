"""One-time Blackwell FP8 preparation, before the parameter server is published.

Operate on host aliases owned by the parameter server. Workers, phase reloads,
expert stacks, and the optional MTP layer therefore all see the same prepared
payload and scales. The on-disk checkpoint and Hopper loading are unchanged.
"""
import logging

import torch

from batchgen_kernels.ue8m0 import ceil_to_ue8m0


def requantize_fp8_weights_(state_dict, *, arch_major, block_size=128):
    """Rescale E4M3 payloads with their scales; return (count, max_abs_error).

    This is strictly a CPU load-time operation. Chunking along N bounds the
    temporary FP32 storage even for large expert tensors. Already-UE8M0 pairs
    retain their exact bytes. ``max_abs_error`` is measured after dequantization.
    """
    if arch_major != 10:
        if arch_major not in (8, 9):
            raise RuntimeError(f"FP8 weight scale policy undefined for SM major {arch_major}")
        return 0, 0.0
    count, max_error = 0, 0.0
    for name, weight in state_dict.items():
        if weight.dtype != torch.float8_e4m3fn:
            continue
        if not name.endswith('.weight'):
            raise ValueError(f"unrecognized FP8 weight name: {name}")
        scale_name = name[:-len('.weight')] + '.weight_scale_inv'
        if scale_name not in state_dict:
            raise ValueError(f"missing FP8 block scales: {scale_name}")
        scale = state_dict[scale_name]
        if weight.device.type != 'cpu' or scale.device.type != 'cpu':
            raise ValueError("UE8M0 weights must be prepared on the host before publication")
        if weight.ndim != 2 or scale.shape != tuple((d + block_size - 1) // block_size for d in weight.shape):
            raise ValueError(f"invalid FP8 block geometry for {name}: {weight.shape}, {scale.shape}")
        new_scale = ceil_to_ue8m0(scale)
        if torch.equal(scale, new_scale):
            continue
        chunk_rows = block_size * 8
        for start in range(0, weight.shape[0], chunk_rows):
            end = min(start + chunk_rows, weight.shape[0])
            first, last = start // block_size, (end + block_size - 1) // block_size
            old = scale[first:last].repeat_interleave(block_size, 0).repeat_interleave(block_size, 1)
            new = new_scale[first:last].repeat_interleave(block_size, 0).repeat_interleave(block_size, 1)
            old, new = old[:end-start, :weight.shape[1]], new[:end-start, :weight.shape[1]]
            values = weight[start:end].float()
            if not bool(torch.isfinite(values).all()):
                raise ValueError(f"non-finite FP8 payload in {name}")
            converted = (values * (old / new)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            error = (converted.float() * new - values * old).abs().max()
            max_error = max(max_error, float(error))
            weight[start:end].copy_(converted)
        scale.copy_(new_scale)
        count += 1
    logging.info("Blackwell UE8M0 weights: converted_tensors=%d max_abs_error=%.9g", count, max_error)
    return count, max_error


def require_parameter_server_ue8m0(server, *, arch_major):
    """Check the native loading API before allocating or reading the checkpoint."""
    if arch_major not in (8, 9, 10):
        raise RuntimeError(f"FP8 weight scale policy undefined for SM major {arch_major}")
    if arch_major == 10 and not callable(getattr(server, 'get_fp8_state_dict', None)):
        raise RuntimeError("Blackwell UE8M0 loading requires get_fp8_state_dict; rebuild the core extension")


def prepare_parameter_server_weights(server, name_map, *, arch_major):
    """Run once after native Init and before any worker obtains host aliases."""
    require_parameter_server_ue8m0(server, arch_major=arch_major)
    if arch_major != 10:
        return 0, 0.0
    tensors = server.get_skeleton_state_dict()
    tensors.update(server.get_fp8_state_dict(name_map))
    return requantize_fp8_weights_(tensors, arch_major=arch_major)
