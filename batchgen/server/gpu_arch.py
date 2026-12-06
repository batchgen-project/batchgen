"""Back-compat shim: detect_gpu_arch moved to batchgen.config.config so the
scheduler and worker can share it without importing the server package."""

MODULE_CONTRACT = {
    "purpose": 'Compatibility re-export of detect_gpu_arch from batchgen.config.config.',
    "state_lifetime": 'stateless',
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}

from batchgen.config.config import detect_gpu_arch

__all__ = ["detect_gpu_arch"]
