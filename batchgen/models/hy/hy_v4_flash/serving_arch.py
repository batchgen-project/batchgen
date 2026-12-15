"""The CUDA architectures with complete HY4 Flash serving paths."""
import torch

from batchgen.contracts.parallel_declaration import UnsupportedLayoutError


def serving_arch(value, *, field: str) -> str:
    """Normalize launch hints and CUDA capabilities without a family fallback."""
    if isinstance(value, tuple) and len(value) == 2 and all(type(n) is int for n in value):
        if value == (9, 0):
            return "hopper"
        if value == (12, 0):
            return "sm120"
        name = f"sm{value[0]}{value[1]}"
    else:
        name = value.lower() if isinstance(value, str) else repr(value)
        if name in ("hopper", "sm90", "sm90a", "sm_90", "sm_90a"):
            return "hopper"
        if name in ("sm120", "sm_120"):
            return "sm120"
        if name.startswith("blackwell"):
            name = "sm100/sm103"
    raise UnsupportedLayoutError(
        f"hy_v4_flash support for {name} is not yet implemented ({field}={value!r}). "
        "Expected Hopper (sm90/sm90a) or sm120."
    )


def layout_arch(args) -> str:
    fields = ("gpu_arch", "machine_family", "compute_capability")
    hints = {key: getattr(args, key) for key in fields if getattr(args, key, None) is not None}
    arches = {serving_arch(value, field=key) for key, value in hints.items()}
    if not arches:
        raise UnsupportedLayoutError("hy_v4_flash requires gpu_arch or a CUDA compute capability")
    if len(arches) != 1:
        raise UnsupportedLayoutError(f"hy_v4_flash conflicting architecture hints {hints}")
    return arches.pop()


def device_arch(device: torch.device) -> str:
    return serving_arch(torch.cuda.get_device_capability(device), field="compute_capability")


def is_sm120(device: torch.device) -> bool:
    return device.type == "cuda" and device_arch(device) == "sm120"
