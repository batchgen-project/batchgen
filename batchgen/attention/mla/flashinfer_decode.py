"""CPU-planned FlashInfer MLA decode with natural-log sink statistics."""

from batchgen.other_kernels.flashinfer_plan import (
    FlashInferMLAPlan,
    prepare_mla_decode,
    run_mla_decode,
)

MODULE_CONTRACT = {
    "purpose": "Re-export FlashInfer MLA decode planning and execution from the leaf kernel helper.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": ("batchgen.other_kernels.flashinfer_plan",),
}

__all__ = ["FlashInferMLAPlan", "prepare_mla_decode", "run_mla_decode"]
