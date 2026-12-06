MODULE_CONTRACT = {
    "purpose": 'Re-export facade for generic paged GPU KV cache Triton kernels.',
    "state_lifetime": 'stateless',
    "owned_mutable_state": (),
    "allowed_collaborators": ('batchgen_kernels.triton.kv_cache',),
}

# Re-export from batchgen_kernels for backward compatibility
from batchgen_kernels.triton.kv_cache import *
