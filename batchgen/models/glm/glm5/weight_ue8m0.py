"""One-time Blackwell FP8 preparation, before the parameter server is published.

Operate on host aliases owned by the parameter server. Workers, phase reloads,
expert stacks, and the optional MTP layer therefore all see the same prepared
payload and scales. The on-disk checkpoint and Hopper loading are unchanged.
"""
import logging

import torch

from batchgen_kernels.ue8m0 import ceil_to_ue8m0


def _requantize_block_chunk(weight_chunk, old_scale, new_scale, block_size):
    """Rescale one FP8 E4M3 chunk to UE8M0 scales; return (converted, finite, max_err)."""
    rows, cols = weight_chunk.shape
    values = weight_chunk.float()
    finite = torch.isfinite(values).all()
    if rows % block_size == 0 and cols % block_size == 0:
        rb, cb = rows // block_size, cols // block_size
        values_b = values.view(rb, block_size, cb, block_size)
        old_b = old_scale[:, None, :, None]
        new_b = new_scale[:, None, :, None]
        converted_b = (values_b * (old_b / new_b)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        unchanged = old_b == new_b
        converted_b = torch.where(unchanged, weight_chunk.view(rb, block_size, cb, block_size), converted_b)
        error = (converted_b.float() * new_b - values_b * old_b).abs().max()
        return converted_b.view(rows, cols), finite, error
    old = old_scale.repeat_interleave(block_size, 0).repeat_interleave(block_size, 1)[:rows, :cols]
    new = new_scale.repeat_interleave(block_size, 0).repeat_interleave(block_size, 1)[:rows, :cols]
    converted = (values * (old / new)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    converted = torch.where(old == new, weight_chunk, converted)
    error = (converted.float() * new - values * old).abs().max()
    return converted, finite, error


def requantize_fp8_weights_(state_dict, *, arch_major, block_size=128, device=None):
    """Rescale E4M3 payloads with their scales; return (count, max_abs_error).

    Operates on host-owned weights before worker publication. Uses ``device``
    (e.g. ``"cuda:0"`` when CUDA is already initialized by the parameter server)
    for hardware FP8 conversion while writing results back to host shared memory.
    Already-UE8M0 pairs retain their exact bytes.
    """
    # SM120 consumes native FP32 block scales, just like SM90.
    if arch_major != 10:
        if arch_major not in (8, 9, 12):
            raise RuntimeError(f"FP8 weight scale policy undefined for SM major {arch_major}")
        return 0, 0.0
    compute_device = torch.device(device) if device is not None else torch.device("cpu")
    use_cuda = compute_device.type == "cuda"
    count = 0
    max_error_t = torch.zeros((), dtype=torch.float32, device=compute_device)
    all_finite_t = torch.ones((), dtype=torch.bool, device=compute_device)
    first_nonfinite_name = None
    try:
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
            if use_cuda:
                w_dev = weight.to(compute_device)
                old_dev = scale.to(compute_device)
                new_dev = new_scale.to(compute_device)
                converted, finite, err = _requantize_block_chunk(w_dev, old_dev, new_dev, block_size)
                all_finite_t = all_finite_t & finite
                max_error_t = torch.maximum(max_error_t, err)
                weight.copy_(converted)
            else:
                chunk_rows = block_size * 8
                for start in range(0, weight.shape[0], chunk_rows):
                    end = min(start + chunk_rows, weight.shape[0])
                    first, last = start // block_size, (end + block_size - 1) // block_size
                    converted, finite, err = _requantize_block_chunk(
                        weight[start:end], scale[first:last], new_scale[first:last], block_size
                    )
                    if not bool(finite):
                        first_nonfinite_name = name
                        raise ValueError(f"non-finite FP8 payload in {name}")
                    max_error_t = torch.maximum(max_error_t, err)
                    weight[start:end].copy_(converted)
            scale.copy_(new_scale)
            count += 1
            if count % 10000 == 0:
                logging.info("Blackwell UE8M0 weights progress: converted_tensors=%d", count)
        if use_cuda:
            host_finite = torch.empty((), dtype=torch.bool)
            host_finite.copy_(all_finite_t)
            if not bool(host_finite):
                raise ValueError(f"non-finite FP8 payload in {first_nonfinite_name or 'checkpoint'}")
        host_err = torch.empty((), dtype=torch.float32)
        host_err.copy_(max_error_t)
        max_error = float(host_err)
    finally:
        if use_cuda:
            torch.cuda.empty_cache()
    logging.info("Blackwell UE8M0 weights: converted_tensors=%d max_abs_error=%.9g device=%s",
                 count, max_error, compute_device)
    return count, max_error


def require_parameter_server_ue8m0(server, *, arch_major):
    """Check the native loading API before allocating or reading the checkpoint."""
    if arch_major not in (8, 9, 10, 12):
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
    device = "cuda:0" if torch.cuda.is_initialized() else "cpu"
    return requantize_fp8_weights_(tensors, arch_major=arch_major, device=device)
